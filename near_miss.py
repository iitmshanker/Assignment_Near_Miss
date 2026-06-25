import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import requests
from shapely.geometry import Point, Polygon

# ---------------------------------------------------------------------------
# Constants!
# ---------------------------------------------------------------------------

CANVAS_W, CANVAS_H = 1920, 1080
FPS = 5
SNOOZE_TIMER = 1  # seconds – minimum gap between Slack alerts for the same ROI
RULE_NAME = "Near Miss Rule"

# Regions of Interest (absolute pixel coords)
REGIONS_OF_INTEREST = [
    [(885, 85), (834, 246), (1228, 260), (1139, 77)],
    [(181, 288), (165, 522), (612, 510), (544, 246)],
]

# Shapely polygons built once and reused each frame
ROI_POLYGONS = [Polygon(roi) for roi in REGIONS_OF_INTEREST]

# Per-class dot colours  (BGR)
CLASS_COLOURS = {
    "person": (0, 255, 0),    # green
    "car":    (0, 128, 255),  # orange
    "truck":  (255, 0, 128),  # magenta
}
DEFAULT_COLOUR = (200, 200, 200)  # grey – fallback for unknown classes

# ROI border colours  (BGR)
ROI_COLOUR_NORMAL = (255, 255, 0)    # yellow
ROI_COLOUR_ALERT  = (0, 0, 255)      # red  – flashes when event is active

DOT_RADIUS   = 8
ALERT_BORDER = 6   # thickness of the ROI polygon when alerting

# Optional hard-coded Slack webhook (overridden by --slack-webhook flag)
SLACK_WEBHOOK: str = "Enter your slack webhook URL"

# ---------------------------------------------------------------------------
# Helper – convert fractional bbox → absolute centre pixel
# ---------------------------------------------------------------------------

def bbox_centre(bbox: dict, frame_w: int, frame_h: int) -> tuple[int, int]:
    """Return the (x, y) pixel centre of a fractional bounding box."""
    cx = (bbox["left"] + bbox["width"]  / 2) * frame_w
    cy = (bbox["top"]  + bbox["height"] / 2) * frame_h
    return int(cx), int(cy)


# ---------------------------------------------------------------------------
# Helper – check whether a point lies inside a given ROI polygon
# ---------------------------------------------------------------------------

def point_in_roi(x: int, y: int, roi_polygon: Polygon) -> bool:
    return roi_polygon.contains(Point(x, y))


# ---------------------------------------------------------------------------
# Event detection
# ---------------------------------------------------------------------------

def detect_events(detections: list, frame_w: int, frame_h: int) -> list[int]:
    """
    Return the indices of ROIs where at least one Person AND one Car are
    both present simultaneously.

    Only the object centre point is used for the containment check to avoid
    false positives where the bounding box straddles a ROI boundary but the
    object itself is outside (matches the brief's false-positive guidance).
    """
    triggered_rois: list[int] = []

    for roi_idx, roi_poly in enumerate(ROI_POLYGONS):
        persons_in_roi = False
        cars_in_roi    = False

        for det in detections:
            cx, cy = bbox_centre(det["bbox"], frame_w, frame_h)
            if not point_in_roi(cx, cy, roi_poly):
                continue
            label = det["class"].lower()
            if label == "person":
                persons_in_roi = True
            elif label == "car":
                cars_in_roi = True

        if persons_in_roi and cars_in_roi:
            triggered_rois.append(roi_idx)

    return triggered_rois


# ---------------------------------------------------------------------------
# Slack notification
# ---------------------------------------------------------------------------

# Tracks the last frame number an alert was sent for each ROI index
_last_alert_frame: dict[int, int] = {}

SNOOZE_FRAMES = int(SNOOZE_TIMER * FPS)  # convert seconds → frames once at startup


def send_slack_alert(
    webhook_url: str,
    timestamp: int,
    rule_name: str,
    camera_name: str,
    roi_index: int,
    frame_num: int,
) -> None:
    """Post a Slack alert, respecting the snooze timer per ROI."""
    last_sent = _last_alert_frame.get(roi_index, -SNOOZE_FRAMES)  # -SNOOZE_FRAMES ensures first frame always fires
    if (frame_num - last_sent) < SNOOZE_FRAMES:
        return  # still within snooze window, skip silently

    _last_alert_frame[roi_index] = frame_num  # record before sending so a network failure doesn't spam

    human_time = datetime.fromtimestamp(timestamp / 1000).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]

    payload = {
        "blocks": [
            {
                "type": "header",
                "text": {
                    "type": "plain_text",
                    "text": "🚨  Safety Event Triggered",
                    "emoji": True,
                },
            },
            {
                "type": "section",
                "fields": [
                    {"type": "mrkdwn", "text": f"*Timestamp:*\n{human_time}"},
                    {"type": "mrkdwn", "text": f"*Rule:*\n{rule_name}"},
                    {"type": "mrkdwn", "text": f"*Camera:*\n{camera_name}"},
                    {"type": "mrkdwn", "text": f"*Region of Interest:*\nROI {roi_index + 1}"},
                    {"type": "mrkdwn", "text": f"*Frame:*\n{frame_num}"},
                ],
            },
            {"type": "divider"},
        ]
    }

    try:
        resp = requests.post(webhook_url, json=payload, timeout=5)
        resp.raise_for_status()
        print(f"  [Slack] Alert sent for frame {frame_num}, ROI {roi_index + 1}")
    except requests.RequestException as exc:
        print(f"  [Slack] WARNING – could not send alert: {exc}", file=sys.stderr)
# ---------------------------------------------------------------------------
# Frame rendering
# ---------------------------------------------------------------------------

def draw_roi(frame: np.ndarray, roi_pts: list, colour: tuple, thickness: int = 2) -> None:
    pts = np.array(roi_pts, dtype=np.int32).reshape((-1, 1, 2))
    cv2.polylines(frame, [pts], isClosed=True, color=colour, thickness=thickness)


def draw_alert_overlay(frame: np.ndarray, roi_pts: list) -> None:
    """Semi-transparent filled polygon + thick red border for event frames."""
    pts = np.array(roi_pts, dtype=np.int32)
    overlay = frame.copy()
    cv2.fillPoly(overlay, [pts], color=(0, 0, 180))
    cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)
    draw_roi(frame, roi_pts, ROI_COLOUR_ALERT, thickness=ALERT_BORDER)


def draw_legend(frame: np.ndarray) -> None:
    """Draw a small class-colour legend in the top-left corner."""
    x, y0 = 20, 30
    for label, colour in CLASS_COLOURS.items():
        cv2.circle(frame, (x + 8, y0), DOT_RADIUS, colour, -1)
        cv2.putText(
            frame, label.capitalize(),
            (x + 22, y0 + 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 1, cv2.LINE_AA,
        )
        y0 += 28


def render_frame(
    frame_data: dict,
    triggered_roi_indices: list[int],
) -> np.ndarray:
    """Produce a single 1920×1080 BGR frame."""
    canvas = np.zeros((CANVAS_H, CANVAS_W, 3), dtype=np.uint8)

    fw = frame_data["frame_width"]
    fh = frame_data["frame_height"]

    # --- Draw ROIs -----------------------------------------------------------
    for roi_idx, roi_pts in enumerate(REGIONS_OF_INTEREST):
        if roi_idx in triggered_roi_indices:
            draw_alert_overlay(canvas, roi_pts)
        else:
            draw_roi(canvas, roi_pts, ROI_COLOUR_NORMAL, thickness=2)

        # ROI label
        label_pos = roi_pts[0]
        cv2.putText(
            canvas, f"ROI {roi_idx + 1}",
            (label_pos[0] + 4, label_pos[1] - 6),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6,
            ROI_COLOUR_ALERT if roi_idx in triggered_roi_indices else ROI_COLOUR_NORMAL,
            1, cv2.LINE_AA,
        )

    # --- Draw detections -----------------------------------------------------
    for det in frame_data["detections"]:
        label  = det["class"].lower()
        colour = CLASS_COLOURS.get(label, DEFAULT_COLOUR)
        cx, cy = bbox_centre(det["bbox"], fw, fh)
        cv2.circle(canvas, (cx, cy), DOT_RADIUS, colour, -1)

        # Small label above the dot
        cv2.putText(
            canvas, label,
            (cx - 20, cy - 12),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1, cv2.LINE_AA,
        )

    # --- Event banner --------------------------------------------------------
    if triggered_roi_indices:
        roi_labels = ", ".join(f"ROI {i + 1}" for i in triggered_roi_indices)
        banner = f"  EVENT: Person + Car detected in {roi_labels}  "
        cv2.rectangle(canvas, (0, CANVAS_H - 60), (CANVAS_W, CANVAS_H), (0, 0, 200), -1)
        cv2.putText(
            canvas, banner,
            (20, CANVAS_H - 20),
            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA,
        )

    # --- HUD: frame info -----------------------------------------------------
    ts_human = datetime.fromtimestamp(frame_data["timestamp"] / 1000).strftime(
        "%Y-%m-%d %H:%M:%S.%f"
    )[:-3]
    cv2.putText(
        canvas,
        f"Frame {frame_data['frame_num']}  |  {ts_human}",
        (20, CANVAS_H - 70),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1, cv2.LINE_AA,
    )

    draw_legend(canvas)

    return canvas


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Assignment")
    parser.add_argument(
        "--annotations", default="annotations.json",
        help="Path to annotations JSON file (default: annotations.json)",
    )
    parser.add_argument(
        "--output", default="output.mp4",
        help="Output video path (default: output.mp4)",
    )
    parser.add_argument(
        "--slack-webhook", default=SLACK_WEBHOOK,
        dest="slack_webhook",
        help="Slack incoming webhook URL (optional)",
    )
    args = parser.parse_args()

    # --- Load annotations ----------------------------------------------------
    annotations_path = Path(args.annotations)
    if not annotations_path.exists():
        sys.exit(f"ERROR: annotations file not found: {annotations_path}")

    with annotations_path.open() as f:
        data = json.load(f)

    cam_name = data.get("cam_name", "Unknown Camera")
    frames   = data["frames"]
    print(f"Loaded {len(frames)} frames from camera '{cam_name}'")

    # --- Video writer --------------------------------------------------------
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(args.output, fourcc, FPS, (CANVAS_W, CANVAS_H))
    if not writer.isOpened():
        sys.exit(f"ERROR: could not open video writer for '{args.output}'")

    # --- Process frames ------------------------------------------------------
    total_events = 0

    for frame_data in frames:
        fw = frame_data["frame_width"]
        fh = frame_data["frame_height"]
        fn = frame_data["frame_num"]

        triggered = detect_events(frame_data["detections"], fw, fh)

        if triggered:
            total_events += 1
            print(f"  Frame {fn:4d} → EVENT in {[i+1 for i in triggered]}")

            if args.slack_webhook:
                for roi_idx in triggered:
                    send_slack_alert(
                        webhook_url=args.slack_webhook,
                        timestamp=frame_data["timestamp"],
                        rule_name=RULE_NAME,
                        camera_name=cam_name,
                        roi_index=roi_idx,
                        frame_num=fn,
                    )

        canvas = render_frame(frame_data, triggered)
        writer.write(canvas)

    writer.release()
    print(f"\nDone. {total_events} event frame(s) detected.")
    print(f"Video saved to: {args.output}")

    if not args.slack_webhook:
        print("\nNote: No --slack-webhook provided; Slack alerts were skipped.")


if __name__ == "__main__":
    main()
