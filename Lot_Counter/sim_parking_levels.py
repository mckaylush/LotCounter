"""
LotCounter Synthetic Multi‑Level Simulator (inter‑floor hops)
-------------------------------------------------------------
Adds random **inter‑floor moves** after cars park so you can exercise all
exit/entrance pairings repeatedly.

Highlights
- **Outside entry counts in** on Level 2 when a car first crosses L2_from_outside
- **Level swaps**: provisional decrement on exit → instant arrival increments dest →
  timeout rolls back source (when stalled)
- **Some cars stay on L2** on spawn (configurable)
- **Inter‑floor hops** after dwell times so parked cars keep moving between levels
  (toggle with key **h**)

Run:
  python sim_parking_levels.py

Controls:
  q / ESC : quit
  space   : pause/resume
  n       : spawn a new car
  p       : stall the **next** car at its next exit (tests timeout/rollback)
  h       : toggle inter‑floor hops ON/OFF

"""
from __future__ import annotations
import random
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

# ==========================
# Config
# ==========================
STAY_ON_L2_PROB = 0.35   # chance a spawned car parks on Level 2 instead of changing levels
HOPS_ENABLED_DEFAULT = True
INTERFLOOR_HOP_PROB = 0.45  # chance a parked car decides to hop to another level after a dwell
DWELL_SECONDS_RANGE = (1.5, 3.2)  # time parked before considering a hop

# ==========================
# Helpers
# ==========================

def resize_for_display(img: np.ndarray, max_width: int = 1180, max_height: int = 780) -> np.ndarray:
    h, w = img.shape[:2]
    scale = min(max_width / w, max_height / h, 1.0)
    if scale < 1.0:
        new_w, new_h = int(w * scale), int(h * scale)
        return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return img

# ==========================
# Geometry / Regions
# ==========================

@dataclass
class Region:
    name: str
    polygon: np.ndarray  # shape (N, 2), dtype=np.int32
    color: Tuple[int, int, int] = (60, 180, 255)

    def contains(self, pt: Tuple[float, float]) -> bool:
        x, y = pt
        return cv2.pointPolygonTest(self.polygon.astype(np.float32), (float(x), float(y)), False) >= 0

    def centroid(self) -> Tuple[int, int]:
        M = cv2.moments(self.polygon)
        if M["m00"] != 0:
            cx = int(M["m10"]/M["m00"])
            cy = int(M["m01"]/M["m00"])
            return cx, cy
        pts = self.polygon
        return int(pts[:,0].mean()), int(pts[:,1].mean())

    def draw(self, img: np.ndarray, thickness: int = 2) -> None:
        cv2.polylines(img, [self.polygon.reshape(-1, 1, 2)], True, self.color, thickness)
        cx, cy = self.centroid()
        cv2.putText(img, self.name, (cx-30, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.color, 1, cv2.LINE_AA)

# ==========================
# Floor
# ==========================

@dataclass
class Floor:
    id: int
    width: int = 900
    height: int = 520
    bg_color: Tuple[int, int, int] = (30, 30, 30)
    slots_capacity: int = 80

    entrance_regions: Dict[str, Region] = field(default_factory=dict)
    exit_regions: Dict[str, Region] = field(default_factory=dict)
    count: int = 0

    def draw_base(self) -> np.ndarray:
        img = np.full((self.height, self.width, 3), self.bg_color, dtype=np.uint8)
        grid_color = (45, 45, 45)
        for x in range(0, self.width, 60):
            cv2.line(img, (x, 0), (x, self.height), grid_color, 1)
        for y in range(0, self.height, 60):
            cv2.line(img, (0, y), (self.width, y), grid_color, 1)
        title = f"Level {self.id} | Count: {self.count} / {self.slots_capacity}"
        cv2.putText(img, title, (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (220, 220, 220), 2, cv2.LINE_AA)
        return img

# ==========================
# Vehicle model
# ==========================

@dataclass
class Vehicle:
    id: int
    floor_id: int
    pos: np.ndarray  # float x,y
    waypoints: List[Tuple[int, float, float]]  # (floor_id, x, y)
    speed_px_per_s: float = 140.0
    radius: int = 8
    color: Tuple[int, int, int] = (80, 230, 100)
    _wp_index: int = 0  # internal
    next_exit_stalls: bool = False  # simulate parking near exit (timeout path)
    has_entered_from_outside: bool = False  # ensure we count once on outside→L2
    next_hop_ts: Optional[float] = None  # time when to consider the next inter-floor hop

    def draw(self, canvas: np.ndarray) -> None:
        cv2.circle(canvas, (int(self.pos[0]), int(self.pos[1])), self.radius, self.color, -1)
        cv2.circle(canvas, (int(self.pos[0]), int(self.pos[1])), self.radius, (0, 0, 0), 1)

    def at_goal(self) -> bool:
        return self._wp_index >= len(self.waypoints)

    def step(self, dt: float) -> None:
        if self.at_goal():
            return
        target_floor, tx, ty = self.waypoints[self._wp_index]
        if self.floor_id != target_floor:
            return
        vec = np.array([tx, ty], dtype=np.float32) - self.pos
        dist = np.linalg.norm(vec)
        if dist < 1e-3:
            self._wp_index += 1
            return
        direction = vec / (dist + 1e-6)
        step_len = self.speed_px_per_s * dt
        if step_len >= dist:
            self.pos = np.array([tx, ty], dtype=np.float32)
            self._wp_index += 1
        else:
            self.pos += direction * step_len

# ==========================
# Counter / Transition Validator
# ==========================

@dataclass
class ProvisionalExit:
    veh_id: int
    from_floor: int
    to_floor: int
    exit_region_name: str
    deadline_ts: float

class LevelCounter:
    def __init__(self, floors: Dict[int, Floor], confirm_timeout_s: float = 5.0):
        self.floors = floors
        self.confirm_timeout_s = confirm_timeout_s
        self.pending: Dict[int, ProvisionalExit] = {}
        self.events: List[str] = []

    def _log(self, msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        self.events.append(f"• {ts}  {msg}")
        self.events = self.events[-8:]

    def outside_entry(self, veh: Vehicle, level_id: int) -> None:
        self.floors[level_id].count += 1
        self._log(f"Car {veh.id} entered the garage on Level {level_id} — counted in")

    def maybe_exit(self, veh: Vehicle, from_floor: int, to_floor: int) -> None:
        if veh.id in self.pending:
            return
        self.floors[from_floor].count = max(0, self.floors[from_floor].count - 1)
        self.pending[veh.id] = ProvisionalExit(
            veh_id=veh.id,
            from_floor=from_floor,
            to_floor=to_floor,
            exit_region_name=f"L{from_floor}_to_L{to_floor}_exit",
            deadline_ts=time.time() + self.confirm_timeout_s,
        )
        self._log(f"Car {veh.id} left Level {from_floor} for Level {to_floor} — waiting to arrive (about {int(self.confirm_timeout_s)}s)")

    def confirm_arrival(self, veh: Vehicle, level_id: int) -> None:
        pend = self.pending.get(veh.id)
        if not pend:
            return
        if level_id == pend.to_floor:
            self.floors[level_id].count += 1
            self._log(f"Car {veh.id} arrived on Level {level_id} — counted in")
            del self.pending[veh.id]

    def tick_timeouts(self) -> List[Tuple[int, int]]:
        now = time.time()
        rolled_back: List[Tuple[int, int]] = []
        expired = [vid for vid, p in self.pending.items() if now >= p.deadline_ts]
        for vid in expired:
            pend = self.pending[vid]
            self.floors[pend.from_floor].count += 1
            self._log(f"Car {vid} did not arrive in time — undoing the leave on Level {pend.from_floor}")
            rolled_back.append((vid, pend.from_floor))
            del self.pending[vid]
        return rolled_back

# ==========================
# Simulator
# ==========================

class MultiLevelSimulator:
    def __init__(self):
        self.levels: Dict[int, Floor] = {1: Floor(1), 2: Floor(2), 3: Floor(3)}
        self._build_default_regions()
        self.counter = LevelCounter(self.levels, confirm_timeout_s=5.0)
        self.vehicles: List[Vehicle] = []
        self.last_id = 0
        self.paused = False
        self.next_car_stalls: bool = False  # toggled by 'p'
        self.hops_enabled: bool = HOPS_ENABLED_DEFAULT  # toggled by 'h'

    def _build_default_regions(self):
        W, H = self.levels[1].width, self.levels[1].height

        def poly(rect):
            x, y, w, h = rect
            return np.array([[x, y], [x+w, y], [x+w, y+h], [x, y+h]], dtype=np.int32)

        # Level 2: entry from outside
        self.levels[2].entrance_regions["from_outside"] = Region("L2_from_outside", poly((20, H//2-50, 120, 100)), (180, 255, 100))

        # Level 2 exits to L1/L3
        self.levels[2].exit_regions["to_L1"] = Region("to_L1", poly((W-180, 60, 140, 90)), (255, 190, 60))
        self.levels[2].exit_regions["to_L3"] = Region("to_L3", poly((W-180, H-150, 140, 90)), (255, 190, 60))

        # Entrances on L1/L3 from L2
        self.levels[1].entrance_regions["from_L2"] = Region("from_L2", poly((40, 60, 140, 90)), (180, 255, 100))
        self.levels[3].entrance_regions["from_L2"] = Region("from_L2", poly((40, H-150, 140, 90)), (180, 255, 100))

        # Exits back to L2 from L1/L3
        self.levels[1].exit_regions["to_L2"] = Region("to_L2", poly((W-180, 60, 140, 90)), (255, 190, 60))
        self.levels[3].exit_regions["to_L2"] = Region("to_L2", poly((W-180, H-150, 140, 90)), (255, 190, 60))

        # Entrances at L2 from L1/L3
        self.levels[2].entrance_regions["from_L1"] = Region("from_L1", poly((40, 60, 140, 90)), (180, 255, 100))
        self.levels[2].entrance_regions["from_L3"] = Region("from_L3", poly((40, H-150, 140, 90)), (180, 255, 100))

        # Starting counts
        self.levels[1].count = 25
        self.levels[2].count = 35
        self.levels[3].count = 30

    def _schedule_next_hop(self, veh: Vehicle) -> None:
        veh.next_hop_ts = time.time() + random.uniform(*DWELL_SECONDS_RANGE)

    def spawn_vehicle(self) -> Vehicle:
        self.last_id += 1
        H = self.levels[2].height
        x0, y0 = 5.0, H/2
        veh = Vehicle(id=self.last_id, floor_id=2, pos=np.array([x0, y0], dtype=np.float32), waypoints=[])
        # Into L2 spawn entrance
        ex, ey = self.levels[2].entrance_regions["from_outside"].centroid()
        veh.waypoints.append((2, ex, ey))

        # Decide destination: some cars stay on L2
        if random.random() < STAY_ON_L2_PROB:
            # Stay on Level 2: go park without exiting
            px = random.randint(200, self.levels[2].width - 200)
            py = random.randint(140, self.levels[2].height - 140)
            veh.waypoints.append((2, px, py))
        else:
            # Choose L1 or L3
            choice = random.choice([1, 3])
            key = "to_L1" if choice == 1 else "to_L3"
            tex, tey = self.levels[2].exit_regions[key].centroid()
            veh.waypoints.append((2, tex, tey))
            # Placeholder parking waypoint on destination; replaced on instant arrival
            px = random.randint(200, self.levels[choice].width - 200)
            py = random.randint(140, self.levels[choice].height - 140)
            veh.waypoints.append((choice, px, py))
            # One‑shot stall flag for timeout testing
            if self.next_car_stalls:
                veh.next_exit_stalls = True
                self.next_car_stalls = False

        self.vehicles.append(veh)
        return veh

    def _send_vehicle_to_entrance_instant(self, veh: Vehicle, to_floor: int, origin_floor: int) -> None:
        entrance_lookup = {
            (2, 1): self.levels[1].entrance_regions["from_L2"],
            (2, 3): self.levels[3].entrance_regions["from_L2"],
            (1, 2): self.levels[2].entrance_regions["from_L1"],
            (3, 2): self.levels[2].entrance_regions["from_L3"],
        }
        reg = entrance_lookup.get((origin_floor, to_floor))
        if reg is None:
            return
        enx, eny = reg.centroid()
        veh.floor_id = to_floor
        veh.pos = np.array([float(enx), float(eny)], dtype=np.float32)
        self.counter.confirm_arrival(veh, level_id=to_floor)
        # Reset path: send to a parking pad on that level
        px = random.randint(200, self.levels[to_floor].width - 200)
        py = random.randint(140, self.levels[to_floor].height - 140)
        veh.waypoints = [(to_floor, px, py)]
        veh._wp_index = 0
        veh.speed_px_per_s = 140.0
        self._schedule_next_hop(veh)

    # --- Per-frame region events & hop logic ---
    def _handle_region_events(self, veh: Vehicle, prev_pos: Tuple[float, float]):
        def crossed(region: Region, before: Tuple[float, float], after: Tuple[float, float]) -> bool:
            return (not region.contains(before)) and region.contains(after)

        fl = self.levels[veh.floor_id]

        # Count in when entering from OUTSIDE to L2 (only once per vehicle)
        if veh.floor_id == 2:
            reg = self.levels[2].entrance_regions["from_outside"]
            if (not veh.has_entered_from_outside) and crossed(reg, prev_pos, tuple(veh.pos)):
                veh.has_entered_from_outside = True
                self.counter.outside_entry(veh, level_id=2)
                # Once in, schedule dwell before potential hop
                self._schedule_next_hop(veh)

        # Leaving a level: exits only -> instant arrival or stall/timeout
        route_map = {
            (2, "to_L1"): 1,
            (2, "to_L3"): 3,
            (1, "to_L2"): 2,
            (3, "to_L2"): 2,
        }
        for key, reg in fl.exit_regions.items():
            if crossed(reg, prev_pos, tuple(veh.pos)):
                to_floor = route_map.get((veh.floor_id, key))
                if to_floor is None:
                    continue
                origin = veh.floor_id
                self.counter.maybe_exit(veh, from_floor=origin, to_floor=to_floor)
                if veh.next_exit_stalls:
                    veh.next_exit_stalls = False
                    veh.speed_px_per_s = 0.0  # freeze to illustrate stall
                else:
                    self._send_vehicle_to_entrance_instant(veh, to_floor=to_floor, origin_floor=origin)

    def _maybe_initiate_hop(self, veh: Vehicle) -> None:
        """If car is parked (no remaining waypoints) and it is time, start a hop to another level."""
        if not self.hops_enabled:
            return
        if not veh.at_goal():
            return
        if veh.next_hop_ts is None or time.time() < veh.next_hop_ts:
            return
        # Decide whether to hop now
        if random.random() >= INTERFLOOR_HOP_PROB:
            # Not this time; schedule the next check
            self._schedule_next_hop(veh)
            return
        # Choose destination: from L2 -> L1/L3; from L1/L3 -> L2
        cur = veh.floor_id
        if cur == 2:
            dest = random.choice([1, 3])
            key = "to_L1" if dest == 1 else "to_L3"
            ex, ey = self.levels[2].exit_regions[key].centroid()
            veh.waypoints = [(2, ex, ey), (dest, ex, ey)]  # dest parking will be replaced on instant arrival
        else:
            dest = 2
            ex, ey = self.levels[cur].exit_regions["to_L2"].centroid()
            veh.waypoints = [(cur, ex, ey), (dest, ex, ey)]
        veh._wp_index = 0
        # Optionally, allow the next hop to stall using the same toggle
        if self.next_car_stalls:
            veh.next_exit_stalls = True
            self.next_car_stalls = False

    def run(self):
        W, H = self.levels[2].width, self.levels[2].height
        layout = np.zeros((H*3 + 40, W, 3), dtype=np.uint8)
        last_time = time.time()

        for _ in range(2):
            self.spawn_vehicle()

        win_name = "LotCounter — Multi-Level Simulator"
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

        while True:
            now = time.time()
            dt = min(0.05, now - last_time)
            last_time = now

            if not self.paused:
                for veh in self.vehicles:
                    before = tuple(veh.pos)
                    veh.step(dt)
                    self._handle_region_events(veh, before)
                    self._maybe_initiate_hop(veh)
                rolled_back = self.counter.tick_timeouts()
                if rolled_back:
                    for vid, from_floor in rolled_back:
                        for veh in self.vehicles:
                            if veh.id == vid:
                                veh.floor_id = from_floor
                                veh.speed_px_per_s = 140.0
                                px = random.randint(200, self.levels[from_floor].width - 200)
                                py = random.randint(140, self.levels[from_floor].height - 140)
                                veh.waypoints = [(from_floor, px, py)]
                                veh._wp_index = 0
                                self._schedule_next_hop(veh)
                                break

            # Compose the 3-level view
            canvases: List[np.ndarray] = []
            for lid in [1, 2, 3]:
                base = self.levels[lid].draw_base()
                for r in self.levels[lid].entrance_regions.values():
                    r.draw(base, 2)
                for r in self.levels[lid].exit_regions.values():
                    r.draw(base, 2)
                for veh in self.vehicles:
                    if veh.floor_id == lid:
                        veh.draw(base)
                canvases.append(base)

            layout[:] = (15, 15, 15)
            y = 20
            for c in canvases:
                layout[y:y+c.shape[0], 0:c.shape[1]] = c
                y += c.shape[0]

            # HUD
            hud = np.full((layout.shape[0], 360, 3), (24, 24, 24), dtype=np.uint8)
            cv2.putText(hud, "Controls:", (16, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (240, 240, 240), 2)
            cv2.putText(hud, "space pause | n new car | p stall next | h hops on/off | q esc quit", (16, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 220, 220), 1)
            total = sum(f.count for f in self.levels.values())
            cv2.putText(hud, f"Total cars parked: {total}", (16, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (80, 220, 255), 2)

            cv2.putText(hud, "On the move:", (16, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220, 220, 220), 1)
            ytxt = 176
            for p in list(self.counter.pending.values())[:8]:
                remain = max(0.0, p.deadline_ts - time.time())
                msg = f"Car {p.veh_id} L{p.from_floor}→L{p.to_floor} ~{remain:0.0f}s"
                cv2.putText(hud, msg, (16, ytxt), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
                ytxt += 22

            cv2.putText(hud, "Recent activity:", (16, 330), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220, 220, 220), 1)
            ytxt = 356
            for line in self.counter.events[-8:]:
                cv2.putText(hud, line, (16, ytxt), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 220, 180), 1)
                ytxt += 20

            cv2.putText(hud, f"Stay on Level 2: {int(STAY_ON_L2_PROB*100)}%", (16, 310), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
            hops_status = "ON" if self.hops_enabled else "OFF"
            cv2.putText(hud, f"Inter-floor hops: {hops_status}", (16, 290), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

            combined = np.zeros((layout.shape[0], layout.shape[1] + hud.shape[1], 3), dtype=np.uint8)
            combined[:, :layout.shape[1]] = layout
            combined[:, layout.shape[1]:] = hud

            display = resize_for_display(combined, max_width=1180, max_height=780)
            cv2.imshow(win_name, display)

            key = cv2.waitKey(10) & 0xFF
            if key in (27, ord('q')):
                break
            elif key == ord(' '):
                self.paused = not self.paused
            elif key == ord('n'):
                self.spawn_vehicle()
            elif key == ord('p'):
                self.next_car_stalls = not self.next_car_stalls
            elif key == ord('h'):
                self.hops_enabled = not self.hops_enabled

        cv2.destroyAllWindows()


if __name__ == "__main__":
    MultiLevelSimulator().run()
