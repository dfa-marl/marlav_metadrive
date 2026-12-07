"""A road-aligned (s, y) frame along one MetaDrive route, shared by ego, target, goal and traffic.

  y  lateral offset in metres from the centre line of lane 0 (the leftmost lane) of the road the point is on,
     positive to the RIGHT; lane k is centred at y = k * lane_width (HighwayEnv: 0, 4, 8; MetaDrive: 0, 3.5, 7).
  s  metres along the route, measured on lane 0 (the "datum"); 0 at the start of the route's first road.
     `s_on_lane(k)` measures along lane k instead: on curves that is the arc length a slot error or gap refers to
     (HighwayEnv measures those in the slot / anchor lane's frame). On straight roads both are identical.

The route is extended by up to EXTEND roads at either end while the neighbouring road is unique, so a car just behind
the route start or past its end still has coordinates. A point that is not longitudinally on any road of the route
(or is more than MAX_OUTSIDE_M beside it) has NO coordinates: locate() returns None. Nothing is extrapolated.
"""
from collections import namedtuple

import numpy as np

EXTEND = 3
END_TOL_M = 0.5       # longitudinal slack at road ends
HINT_TOL_M = 2.0      # slack when the road is the one MetaDrive says the vehicle is on
MAX_OUTSIDE_M = 15.0  # how far beside the lanes a point may be

RoadPoint = namedtuple("RoadPoint", "road s y lane heading width lanes")


class RouteFrame:
    def __init__(self, road_network, route):
        roads = [(a, b) for a, b in zip(route[:-1], route[1:])]
        before = 0
        for _ in range(EXTEND):
            start = roads[0][0]
            prev = [(s, start) for s, ends in road_network.graph.items() if start in ends]
            if len(prev) != 1 or prev[0] in roads:
                break
            roads.insert(0, prev[0])
            before += 1
        for _ in range(EXTEND):
            end = roads[-1][1]
            nxt = [(end, e) for e in road_network.graph.get(end, {})]
            if len(nxt) != 1 or nxt[0] in roads:
                break
            roads.append(nxt[0])
        self.roads = roads
        self.lanes = [road_network.graph[a][b] for a, b in roads]
        self.index = {r: i for i, r in enumerate(roads)}
        width = max(len(l) for l in self.lanes)
        starts = np.zeros((len(roads), width))
        for k in range(width):
            lengths = [l[min(k, len(l) - 1)].length for l in self.lanes]
            cum = np.concatenate([[0.0], np.cumsum(lengths)[:-1]])
            starts[:, k] = cum - cum[before]
        self.starts = starts

    def _try(self, i, position, tol):
        """(distance outside the road footprint, s0 local, y) on road i, or None if not longitudinally on it."""
        lanes = self.lanes[i]
        lane = lanes[0]
        try:
            long, lat = lane.local_coordinates(position)
        except ValueError:  # CircularLane: longitude undetermined
            return None
        if not -tol <= long <= lane.length + tol:
            return None
        outside = max(0.0, -lat, lat - (len(lanes) - 1) * lane.width)
        if outside > MAX_OUTSIDE_M:
            return None
        return outside, float(long), float(lat)

    def locate(self, position, hint=None):
        """RoadPoint for `position`, or None. `hint` = (start, end) road MetaDrive localises the object on."""
        best = None
        if hint is not None and tuple(hint[:2]) in self.index:
            i = self.index[tuple(hint[:2])]
            r = self._try(i, position, HINT_TOL_M)
            if r is not None and r[0] <= self.lanes[i][0].width:
                best = (i, r)
        if best is None:
            found = [(i, r) for i in range(len(self.roads)) for r in [self._try(i, position, END_TOL_M)]
                     if r is not None]
            if not found:
                return None
            best = min(found, key=lambda ir: ir[1][0])
        i, (_, long, y) = best
        lanes = self.lanes[i]
        lane = lanes[0]
        k = int(np.clip(round(y / lane.width), 0, len(lanes) - 1))
        heading = float(lane.heading_theta_at(float(np.clip(long, 0.0, lane.length))))
        return RoadPoint(i, float(self.starts[i, 0] + long), y, k, heading, float(lane.width), len(lanes))

    def s_on_lane(self, point, position, k):
        """Route distance of `position` (located as `point`) measured along lane k."""
        lanes = self.lanes[point.road]
        k = min(k, len(lanes) - 1)
        return float(self.starts[point.road, k] + lanes[k].local_coordinates(position)[0])

    def s_of_lane_point(self, lane_index, longitudinal):
        """Route distance (along its own lane) of a point given as lane index + longitude, or None if off route."""
        i = self.index.get((lane_index[0], lane_index[1]))
        return None if i is None else float(self.starts[i, lane_index[2]] + longitudinal)


def road_velocity(velocity, heading):
    """World velocity -> (along the road, to the right of the road), m/s."""
    vx, vy = float(velocity[0]), float(velocity[1])
    c, s = np.cos(heading), np.sin(heading)
    return float(vx * c + vy * s), float(vx * s - vy * c)
