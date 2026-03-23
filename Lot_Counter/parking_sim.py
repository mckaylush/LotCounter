# parking_counter_v4_fixed.py
from __future__ import annotations
import math, random, time, argparse
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional
import numpy as np, cv2

Point = Tuple[float, float]

# ---------------- geometry ----------------
def signed_distance_to_line(p: Point, a: Point, b: Point) -> float:
    (x, y), (x1, y1), (x2, y2) = p, a, b
    dx, dy = x2 - x1, y2 - y1
    return ((x - x1) * (-dy) + (y - y1) * (dx)) / (math.hypot(dx, dy) + 1e-9)

def segments_intersect(p1: Point, p2: Point, q1: Point, q2: Point) -> bool:
    def orient(a,b,c): return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])
    def onseg(a,b,c):
        return (min(a[0],b[0])-1e-9 <= c[0] <= max(a[0],b[0])+1e-9 and
                min(a[1],b[1])-1e-9 <= c[1] <= max(a[1],b[1])+1e-9)
    o1,o2,o3,o4 = orient(p1,p2,q1), orient(p1,p2,q2), orient(q1,q2,p1), orient(q1,q2,p2)
    if (o1==0 and onseg(p1,p2,q1)) or (o2==0 and onseg(p1,p2,q2)) or (o3==0 and onseg(q1,q2,p1)) or (o4==0 and onseg(q1,q2,p2)):
        return True
    return (o1>0)!=(o2>0) and (o3>0)!=(o4>0)

def point_in_polygon(pt: Point, poly: List[Point]) -> bool:
    x, y = pt
    inside = False
    for i in range(len(poly)):
        x1,y1 = poly[i]; x2,y2 = poly[(i+1)%len(poly)]
        if ((y1>y)!=(y2>y)) and (x < (x2-x1)*(y-y1)/(y2-y1+1e-12)+x1):
            inside = not inside
    return inside

# ---------------- counter & gate ----------------
@dataclass
class Gate:
    a: Point; b: Point
    def side(self, p: Point) -> float: return signed_distance_to_line(p, self.a, self.b)
    def crossed(self, p_prev: Point, p_now: Point) -> Optional[str]:
        # NOTE: Option A — flipped semantics for your layout
        if not segments_intersect(p_prev, p_now, self.a, self.b):
            return None
        s0, s1 = self.side(p_prev), self.side(p_now)
        # Previously: s0<0,s1>0 -> "IN". Now flipped to match your scene.
        if s0 < 0 and s1 > 0:
            return "OUT"
        if s0 > 0 and s1 < 0:
            return "IN"
        return None

@dataclass
class ParkingCounter:
    gate: Gate
    count: int = 0
    last_pos: Dict[int, Point] = field(default_factory=dict)
    def process(self, track_id: int, prev_pos: Point, now_pos: Point) -> Optional[str]:
        if track_id not in self.last_pos:
            self.last_pos[track_id] = now_pos
            return None
        event = self.gate.crossed(prev_pos, now_pos)
        if event == "IN": self.count += 1
        elif event == "OUT": self.count = max(0, self.count - 1)
        self.last_pos[track_id] = now_pos
        return event

# ---------------- spots ----------------
@dataclass
class Spot:
    cx: int; cy: int; w: int; h: int; hidden: bool=False; occupied: bool=False
    def rect(self): return (int(self.cx - self.w//2), int(self.cy - self.h//2),
                            int(self.cx + self.w//2), int(self.cy + self.h//2))
    def center(self) -> Point: return (float(self.cx), float(self.cy))

# ---------------- car ----------------
class Car:
    _next = 1
    def __init__(self, path_in: List[Point], speed: float, dwell_frames: int, spot_idx: int):
        self.id = Car._next; Car._next += 1
        self.speed = max(1.8, float(speed))
        self.path = path_in[:]         # mutable; later replaced with exit path
        self.idx = 0
        self.pos = self.path[0]; self.prev = self.path[0]
        self.state = "to_spot"         # to_spot -> parked -> to_exit -> done
        self.dwell = int(dwell_frames) # frames to remain parked
        self.spot_idx = spot_idx

    def step(self):
        if self.state == "parked":
            if self.dwell > 0: self.dwell -= 1
            return self.pos, self.prev

        if self.idx >= len(self.path)-1:
            if self.state == "to_spot":
                self.state = "parked"
            else:
                self.state = "done"
            return self.pos, self.prev

        self.prev = self.pos
        x,y = self.pos; tx,ty = self.path[self.idx+1]
        dx,dy = tx-x, ty-y; d = math.hypot(dx,dy)
        if d <= self.speed:
            self.pos = (tx,ty); self.idx += 1
        else:
            self.pos = (x + self.speed*dx/d, y + self.speed*dy/d)
        return self.pos, self.prev

    def assign_exit(self, gate_y: float, gate_x_range: Tuple[float,float]):
        gx = random.uniform(gate_x_range[0], gate_x_range[1])
        current = self.pos
        gate_in = (gx, gate_y - 3)   # just inside
        outside = (gx, gate_y + 60)  # outside
        self.path = [current, gate_in, outside]
        self.idx = 0
        self.state = "to_exit"

    def done(self) -> bool: return self.state == "done"

# ---------------- app ----------------
class App:
    def __init__(self, W=1280, H=720):
        self.W, self.H = W, H
        self.sidebar_w = int(0.33 * W); self.canvas_w = W - self.sidebar_w

        # theme
        self.bg=(15,15,18); self.grid=(36,36,40); self.text=(230,230,230); self.dim=(165,165,175)
        self.green=(90,210,140); self.cyan=(120,210,255)

        # regions
        self.parking_poly = [(60, 80), (self.canvas_w-60, 80),
                             (self.canvas_w-60, self.H-80), (60, self.H-80)]
        gy = self.parking_poly[3][1]
        self.gate = Gate(a=(self.canvas_w//2 - 80, gy), b=(self.canvas_w//2 + 80, gy))
        self.gate_x_range = (min(self.gate.a[0], self.gate.b[0]) + 5,
                             max(self.gate.a[0], self.gate.b[0]) - 5)
        self.camera_fov = [(30,30),(self.canvas_w-30,30),(self.canvas_w-30,self.H-30),(30,self.H-30)]
        self.occlusion_poly = [(self.canvas_w//2+30, 210), (self.canvas_w//2+190,210),
                               (self.canvas_w//2+190,330), (self.canvas_w//2+30,330)]

        # spots (35 total; enforce exactly 3 in blind zone)
        self.spots = self._make_spots()

        # sim state
        self.counter = ParkingCounter(self.gate)
        self.cars: List[Car] = []
        self.events: List[str] = []
        self.t = 0
        self.paused = False
        self.auto_arrivals = True
        self.spawn_cooldown = 0
        self.dwell_seconds = 10  # adjustable with [ / ]

        cv2.namedWindow("Parking Counter (fixed)")
        random.seed(22)

    def _make_spots(self) -> List[Spot]:
        left, top = self.parking_poly[0]; right, bottom = self.parking_poly[2]
        cols, rows = 7, 5
        spot_w, spot_h = 60, 28
        margin_x, margin_y = 90, 120
        gap_x, gap_y = 20, 28
        usable_w = (right-left) - 2*margin_x
        usable_h = (bottom-top) - 2*margin_y
        pitch_x = max((usable_w - cols*spot_w) / (cols-1), gap_x)
        pitch_y = max((usable_h - rows*spot_h) / (rows-1), gap_y)

        spots=[]
        for r in range(rows):
            for c in range(cols):
                cx = int(left + margin_x + spot_w/2 + c*(spot_w + pitch_x))
                cy = int(top  + margin_y + spot_h/2 + r*(spot_h + pitch_y))
                hidden = point_in_polygon((cx,cy), self.occlusion_poly)
                spots.append(Spot(cx, cy, spot_w, spot_h, hidden))

        # ensure exactly 3 hidden
        hid = [i for i,s in enumerate(spots) if s.hidden]
        if len(hid) > 3:
            for i in hid[3:]: spots[i].hidden=False
        elif len(hid) < 3:
            occ_cx = int(sum(p[0] for p in self.occlusion_poly)/4)
            occ_cy = int(sum(p[1] for p in self.occlusion_poly)/4)
            free = [i for i,s in enumerate(spots) if not s.hidden]
            free.sort(key=lambda i: (spots[i].cx-occ_cx)**2 + (spots[i].cy-occ_cy)**2)
            for i in free[:(3-len(hid))]: spots[i].hidden=True
        return spots

    # helpers
    def visible(self, p: Point) -> bool:
        return point_in_polygon(p, self.camera_fov) and not point_in_polygon(p, self.occlusion_poly)
    def free_spot_indices(self): return [i for i,s in enumerate(self.spots) if not s.occupied]

    # spawns (enter -> park -> exit later)
    def spawn_car(self) -> bool:
        free = self.free_spot_indices()
        if not free: return False
        spot_idx = random.choice(free)
        spot = self.spots[spot_idx]
        gy = self.gate.a[1]
        gx = random.uniform(*self.gate_x_range)
        start = (gx, gy+60)     # outside
        gate_in = (gx, gy-3)    # just inside (ensures an IN crossing)
        target = spot.center()
        dwell_frames = int(self.dwell_seconds * 30)

        car = Car([start, gate_in, target], speed=random.uniform(2.0, 3.8),
                  dwell_frames=dwell_frames, spot_idx=spot_idx)
        self.cars.append(car)
        spot.occupied = True
        return True

    # step
    def step(self):
        # schedule arrivals
        if self.auto_arrivals:
            if self.spawn_cooldown <= 0:
                if self.spawn_car(): self.spawn_cooldown = random.randint(35, 100)
            else:
                self.spawn_cooldown -= 1

        # move cars; assign exit path when dwell completes
        gy = self.gate.a[1]
        for car in list(self.cars):
            if car.state == "parked" and car.dwell <= 0:
                # free the spot and route back through the SAME gate
                if car.spot_idx is not None:
                    self.spots[car.spot_idx].occupied = False
                    car.spot_idx = None
                car.assign_exit(gy, self.gate_x_range)

            pos, prev = car.step()

            # update counter only when crossing the gate
            event = self.counter.process(car.id, prev, pos)
            if event:
                self.events.append(f"{time.strftime('%H:%M:%S')}  Car {car.id} {event} -> {self.counter.count}")

            if car.done():
                self.cars.remove(car)

        self.t += 1

    # drawing
    def draw_grid(self, img, spacing=40):
        for x in range(0, self.canvas_w, spacing): cv2.line(img, (x,0), (x,self.H), self.grid, 1)
        for y in range(0, self.H, spacing): cv2.line(img, (0,y), (self.canvas_w,y), self.grid, 1)

    def draw_canvas(self, frame):
        cv2.rectangle(frame, (0,0), (self.canvas_w,self.H), self.bg, -1)
        self.draw_grid(frame)

        # blind zone
        occ = np.array(self.occlusion_poly, np.int32)
        cv2.fillPoly(frame, [occ], (40,40,45))
        cv2.polylines(frame, [occ], True, (95,95,105), 1)
        cv2.putText(frame, "camera blind zone", (int(self.occlusion_poly[0][0])+4, int(self.occlusion_poly[0][1])-6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150,150,160), 1, cv2.LINE_AA)

        # lot outline
        arr = np.array(self.parking_poly, np.int32)
        cv2.polylines(frame, [arr], True, (70,180,120), 2)

        # single prominent counter
        cv2.putText(frame, f"Cars inside: {self.counter.count}",
                    (24, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (200,200,210), 2, cv2.LINE_AA)

        # spots
        for s in self.spots:
            x1,y1,x2,y2 = s.rect()
            if s.occupied:
                cv2.rectangle(frame, (x1,y1), (x2,y2), (70,160,230), -1)
                cv2.rectangle(frame, (x1,y1), (x2,y2), (40,110,170), 2)
            else:
                cv2.rectangle(frame, (x1,y1), (x2,y2), self.green, 2)
            if s.hidden:
                cv2.line(frame, (x1,y1), (x2,y2), (120,120,130), 1)
                cv2.line(frame, (x1,y2), (x2,y1), (120,120,130), 1)

        # gate
        ax,ay = map(int, self.gate.a); bx,by = map(int, self.gate.b)
        cv2.arrowedLine(frame, (ax,ay), (bx,by), (0,180,90), 4, tipLength=0.10)
        cv2.putText(frame, "entrance / exit", (min(ax,bx)+6, ay-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (160,230,190), 1, cv2.LINE_AA)

        # cars (blue if visible, gray if in blind zone)
        for car in self.cars:
            x,y = int(car.pos[0]), int(car.pos[1])
            col = self.cyan if self.visible(car.pos) else (80,80,85)
            cv2.circle(frame, (x,y), 6, col, -1)
            cv2.putText(frame, f"{car.id}", (x+8,y-8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (210,210,210), 1, cv2.LINE_AA)

        # bottom status
        occu = sum(s.occupied for s in self.spots)
        status = "PAUSED" if self.paused else "RUNNING"
        cv2.putText(frame, f"{status} | Spots in use: {occu}/35 | Dwell: {self.dwell_seconds}s",
                    (24, self.H-22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180,180,190), 1, cv2.LINE_AA)

    def draw_sidebar(self, frame):
        x0 = self.canvas_w
        cv2.rectangle(frame, (x0,0), (self.W,self.H), (25,25,30), -1)
        y=30
        def put(txt, size=0.7, col=None, step=26, bold=False):
            nonlocal y
            cv2.putText(frame, txt, (x0+16,y), cv2.FONT_HERSHEY_SIMPLEX, size, col or self.text, 2 if bold else 1, cv2.LINE_AA); y+=step
        put("Controls", 0.9, self.text, 30, True)
        put("Space: Play / Pause")
        put("N: Spawn one car")
        put("A: Auto-arrivals on/off")
        put("[ / ]: - / + dwell time")
        put("R: Reset    Q/Esc: Quit")
        y+=10
        put("Recent activity", 0.85, self.dim, 30, True)
        for msg in self.events[-14:]:
            put("• "+msg, 0.55, self.text, 20)

    def draw(self):
        frame = np.zeros((self.H, self.W, 3), dtype=np.uint8)
        self.draw_canvas(frame); self.draw_sidebar(frame)
        cv2.imshow("Parking Counter (fixed)", frame)

    # loop & keys
    def handle_keys(self) -> bool:
        key = cv2.waitKey(10) & 0xFF
        if key == 255: return True
        if key == ord(' '): self.paused = not self.paused
        elif key in (ord('n'),ord('N')): self.spawn_car()
        elif key in (ord('a'),ord('A')): self.auto_arrivals = not self.auto_arrivals
        elif key == ord('['): self.dwell_seconds = max(2, self.dwell_seconds-1)
        elif key == ord(']'): self.dwell_seconds = min(120, self.dwell_seconds+1)
        elif key in (ord('r'),ord('R')): self.__init__(self.W, self.H)
        elif key in (ord('q'), 27): return False
        return True

    def run(self):
        while True:
            if not self.handle_keys(): break
            if not self.paused:
                if self.auto_arrivals:
                    if self.spawn_cooldown <= 0:
                        if self.spawn_car(): self.spawn_cooldown = random.randint(35, 100)
                    else:
                        self.spawn_cooldown -= 1
                self.step()
            self.draw()

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--size", default="1280x720")
    args = ap.parse_args()
    try: W,H = map(int, args.size.lower().split("x"))
    except: W,H = 1280,720
    App(W,H).run()

if __name__ == "__main__":
    main()
