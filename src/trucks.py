"""Greedy truck routes. Positive plan values are pickups, negative are drop-offs."""
import numpy as np


def drop_off(position, load, plan, minutes, stop, per_bike):
    """Time needed to empty the truck, always using the nearest station with room."""
    room = np.maximum(-plan, 0)
    total = 0.0
    while load:
        options = np.flatnonzero(room)
        if not len(options):
            return np.inf
        nearest = options[np.argmin(minutes[position, options])]
        bikes = min(load, room[nearest])
        total += minutes[position, nearest] + stop + per_bike * bikes
        load -= bikes
        room[nearest] = 0
        position = nearest
    return total


def route(plan, minutes, capacity, shift, stop, per_bike):
    """Build one truck's route, choosing the most bikes handled per minute.

    A pickup is only allowed if the truck can still empty itself before the
    shift ends. Changes plan in place. Returns a list of (station, bikes),
    where positive bikes are loaded and negative bikes are unloaded.
    """
    stops, load, left, position = [], 0, float(shift), None
    while True:
        travel = np.zeros(len(plan)) if position is None else minutes[position]
        bikes = np.where(plan > 0, np.minimum(plan, capacity - load), np.minimum(-plan, load))
        time = travel + stop + per_bike * bikes
        rate = np.where((bikes > 0) & (time <= left), bikes / time, 0)
        for station in np.argsort(-rate, kind="stable"):
            if rate[station] == 0:
                return stops
            change = int(bikes[station]) if plan[station] > 0 else -int(bikes[station])
            plan[station] -= change
            if drop_off(station, load + change, plan, minutes, stop, per_bike) <= left - time[station]:
                break
            plan[station] += change
        else:
            return stops
        stops.append((int(station), change))
        load += change
        left -= time[station]
        position = station
