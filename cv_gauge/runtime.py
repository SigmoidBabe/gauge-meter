"""Session-scoped gauge angle events backed by a shared TensorRT engine."""
import math

from .engine import GaugeEngine
from .motion import estimate, grayscale


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _point(value, name):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{name} must be [x, y]")
    return [_number(value[0], name), _number(value[1], name)]


def _inside(point, polygon):
    x, y = point
    inside = False
    for a, b in zip(polygon, polygon[1:] + polygon[:1]):
        cross = (x - a[0]) * (b[1] - a[1]) - (y - a[1]) * (b[0] - a[0])
        if abs(cross) < 1e-8 and min(a[0], b[0]) <= x <= max(a[0], b[0]) and min(a[1], b[1]) <= y <= max(a[1], b[1]):
            return True
        if (a[1] > y) != (b[1] > y) and x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0]:
            inside = not inside
    return inside


def _angle(center, point):
    return math.degrees(math.atan2(center[1] - point[1], point[0] - center[0]))


def _difference(a, b):
    return abs((a - b + 180) % 360 - 180)


class GaugeRuntime:
    def __init__(self, config):
        model = config.get('model') if isinstance(config, dict) else None
        keypoint_model = model.get('gauge_keypoint') if isinstance(model, dict) else None
        engine_path = keypoint_model.get('engine') if isinstance(keypoint_model, dict) else None
        if not isinstance(engine_path, str) or not engine_path:
            raise ValueError('config.model.gauge_keypoint.engine is required')
        confidence = _number(config.get('confidence', 0.3), 'confidence')
        keypoint = _number(config.get('keypoint_confidence', 0.3), 'keypoint_confidence')
        iou = _number(config.get('iou_threshold', 0.45), 'iou_threshold')
        if any(not 0 <= n <= 1 for n in (confidence, keypoint, iou)):
            raise ValueError('confidence and IoU thresholds must be between 0 and 1')
        self.engine = GaugeEngine(engine_path, confidence, keypoint, iou)
        self.sessions = {}

    def create_session(self, session):
        sid, camera = session.get('session_id'), session.get('camera_id')
        if not isinstance(sid, str) or not sid or not isinstance(camera, str) or not camera:
            raise ValueError('session_id and camera_id must be nonempty strings')
        if sid in self.sessions:
            raise ValueError(f'session already exists: {sid}')
        zones = session.get('zones')
        if not isinstance(zones, list) or not zones:
            raise ValueError('zones must be a nonempty list')
        parsed = []
        ids = set()
        references = {}
        reference_threshold = None
        for index, zone in enumerate(zones):
            if not isinstance(zone, dict):
                raise ValueError('each zone must be an object')
            zone_config = zone.get('config', {})
            if not isinstance(zone_config, dict):
                raise ValueError('zone config must be an object')
            threshold = zone_config.get('angle_change_threshold')
            if threshold is not None:
                threshold = _number(threshold, 'angle_change_threshold')
                if not 0 < threshold <= 180:
                    raise ValueError('angle_change_threshold must be greater than 0 and at most 180')
            if zone.get('type') == 'point':
                if threshold is not None:
                    if reference_threshold is not None and reference_threshold != threshold:
                        raise ValueError('point zone angle_change_threshold values must match')
                    reference_threshold = threshold
                name = zone.get('zone_name')
                if name not in ('minimum point', 'maximum point'):
                    raise ValueError('point zone_name must be minimum point or maximum point')
                if name in references:
                    raise ValueError(f'duplicate {name} zone')
                points = zone.get('points')
                if not isinstance(points, list) or len(points) != 1:
                    raise ValueError('point zones must contain exactly one point')
                point = _point(points[0], name)
                if any(not 0 <= coordinate <= 1 for coordinate in point):
                    raise ValueError('point zone coordinates must be normalized between 0 and 1')
                references[name] = point
                continue
            zone_id = zone.get('id', str(index))
            if not isinstance(zone_id, str) or not zone_id or zone_id in ids:
                raise ValueError('zone IDs must be unique nonempty strings')
            ids.add(zone_id)
            points = zone.get('points')
            if not isinstance(points, list) or len(points) < 3:
                raise ValueError('zone points must contain at least three vertices')
            polygon = [_point(p, 'zone point') for p in points]
            parsed.append({'id': zone_id, 'points': polygon, 'raw': zone, 'threshold': threshold})
        if references and len(references) != 2:
            raise ValueError('both minimum point and maximum point zones are required')
        if not parsed and references:
            parsed.append({'id': 'gauge', 'points': None, 'raw': {}, 'threshold': None})
        for zone in parsed:
            raw = zone.pop('raw')
            if zone['threshold'] is None:
                zone['threshold'] = reference_threshold if reference_threshold is not None else 1.0
            if references:
                zone['min_point'] = references['minimum point']
                zone['max_point'] = references['maximum point']
                zone['normalized'] = True
            else:
                minimum = _point(raw.get('min_point'), 'min_point')
                maximum = _point(raw.get('max_point'), 'max_point')
                if minimum == maximum or not _inside(minimum, zone['points']) or not _inside(maximum, zone['points']):
                    raise ValueError('distinct min_point and max_point must be inside their zone')
                zone['min_point'], zone['max_point'] = minimum, maximum
        cfg = session.get('config') or {}
        if not isinstance(cfg, dict):
            raise ValueError('session config must be an object')
        motion_threshold = _number(cfg.get('camera_shift_threshold_pixels', 3.0), 'camera_shift_threshold_pixels')
        if motion_threshold <= 0:
            raise ValueError('camera_shift_threshold_pixels must be greater than 0')
        self.sessions[sid] = {'camera': camera, 'zones': parsed,
                              'motion_threshold': motion_threshold, 'motion_reference': None,
                              'camera_shifted': False,
                              'angles': {}, 'sequence': None, 'timestamp': None}

    def process_frame(self, frame, session_ids):
        states = []
        for sid in session_ids:
            if sid not in self.sessions:
                raise ValueError(f'unknown session: {sid}')
            state = self.sessions[sid]
            if state['camera'] != frame['camera_id']:
                raise ValueError(f'camera mismatch for session {sid}')
            states.append((sid, state))
        if not states:
            return {}
        detections = self.engine.infer(frame['image'])
        gray = grayscale(frame['image'])
        results = {}
        for sid, state in states:
            if ((state['sequence'] is not None and frame['sequence'] <= state['sequence']) or
                    (state['timestamp'] is not None and frame['timestamp_ns'] <= state['timestamp'])):
                state['angles'].clear()
                state['motion_reference'] = None
            state['sequence'], state['timestamp'] = frame['sequence'], frame['timestamp_ns']
            reference = state['motion_reference']
            if reference is None or reference.shape != gray.shape:
                state['motion_reference'] = gray
                state['camera_shifted'] = False
                motion = {'status': 'initializing', 'moved': None, 'shift_pixels': None, 'valid_fraction': 0.0}
            else:
                motion = estimate(reference, gray, state['motion_threshold'])
            readings, events, frame_boxes = [], [], []
            if motion['moved'] is not None:
                if motion['moved'] and not state['camera_shifted']:
                    events.append({'data': {'event_type': 'camera_shifted', 'message': 'Camera Shifted',
                                            'camera_motion': motion}, 'boxes': []})
                state['camera_shifted'] = motion['moved']
            for zone in state['zones']:
                # NMS produces descending confidence; choose one gauge per zone.
                detection = next((d for d in detections if zone['points'] is None or _inside([(d[0]+d[2])/2, (d[1]+d[3])/2], zone['points'])), None)
                if detection is None:
                    continue
                x1, y1, x2, y2, confidence, cx, cy, center_conf, tx, ty, tip_conf = detection
                center = [(x1 + x2) / 2, (y1 + y2) / 2]
                tip = [tx, ty]
                minimum, maximum = zone['min_point'], zone['max_point']
                if zone.get('normalized'):
                    height, width = frame['image'].shape[:2]
                    minimum = [minimum[0] * width, minimum[1] * height]
                    maximum = [maximum[0] * width, maximum[1] * height]
                if center == tip or center == minimum or center == maximum:
                    continue
                angle = _angle(center, tip)
                reading = {'zone_id': zone['id'], 'angle': angle,
                           'min_angle': _angle(center, minimum),
                           'max_angle': _angle(center, maximum),
                           'center': center, 'needle_tip': tip, 'confidence': confidence,
                           'center_keypoint_confidence': center_conf, 'needle_keypoint_confidence': tip_conf}
                box = {'box': [x1, y1, x2, y2], 'label': f"Gauge {zone['id']}: {angle:.2f} deg"}
                readings.append(reading)
                frame_boxes.append(box)
                previous = state['angles'].get(zone['id'])
                if not state['camera_shifted'] and (previous is None or _difference(angle, previous) >= zone['threshold']):
                    events.append({'data': {**reading, 'event_type': 'angle_change'}, 'boxes': [box]})
                    state['angles'][zone['id']] = angle
            results[sid] = {'snapshot': {'gauges': readings, 'camera_motion': motion}, 'frame_boxes': frame_boxes, 'events': events}
        return results

    def close_session(self, session_id):
        self.sessions.pop(session_id, None)

    def close(self):
        self.sessions.clear()
        if self.engine is not None:
            self.engine.close()
            self.engine = None
