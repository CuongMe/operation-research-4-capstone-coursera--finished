"""Instance builder, route evaluation, ALNS, current-practice simulation, profit ceiling and plan checker."""
from types import SimpleNamespace

import highspy
import numpy as np
import pandas as pd
from numba import njit

START, END = 14 * 60, 22 * 60               # shift, minutes after midnight
DETOUR = 1.334                              # road miles per straight-line mile (01_data)
GASOLINE, ANYTIME, AT_END = 0, 1, 2         # charging policies


def instance(trips, sites, speed, wait=10, kwh_mile=0.30, kw=44, share=1.0, run_cost=0.10, wait_cost=0.10, taxi_cost=150, taxis=60, battery=75, start=START, end=END, slow=1.0):
    """Nodes are the trips 0..n-1, the depot n and the charging sites n+1, n+2, ..."""
    n, s = len(trips), len(sites)
    depot = sites[sites.site == "Court Square"].iloc[0]  # Long Island City, next to the Court Square garage
    x_in, y_in = np.r_[trips.x1, depot.x, sites.x], np.r_[trips.y1, depot.y, sites.y]
    x_out, y_out = np.r_[trips.x2, depot.x, sites.x], np.r_[trips.y2, depot.y, sites.y]
    miles = np.maximum(np.hypot(x_out[:, None] - x_in, y_out[:, None] - y_in) * DETOUR, 0.4)
    ready = np.r_[trips.ready, [start] * (s + 1)].astype(float)
    hour = np.r_[trips.ready // 60, [0] * (s + 1)].astype(int)
    hour = np.where(hour[None] > 0, hour[None], np.where(hour[:, None] > 0, hour[:, None], start // 60))  # hour of the next trip, else of the last one
    minutes = miles / speed.mph.reindex(range(25)).ffill().bfill().values[hour] * 60 * slow
    late = np.r_[trips.ready + wait, [end] * (s + 1)].astype(float)
    service = np.r_[trips.minutes * slow, [0] * (s + 1)].astype(float)
    trip_miles = np.r_[trips.miles, [0] * (s + 1)].astype(float)
    fare = np.r_[trips.fare, [0] * (s + 1)].astype(float)
    return SimpleNamespace(n=n, taxis=taxis, miles=miles, minutes=minutes, ready=ready, late=late, service=service, trip_miles=trip_miles, fare=fare, x=x_in, y=y_in,
                           plug_site=np.repeat(np.arange(s), sites.free_chargers.astype(int)), fee=sites.fee.values.astype(float), free_kwh=sites.free_kwh.values.astype(float),
                           par=np.array([start, end, kwh_mile, kw / 60, share, run_cost, wait_cost, taxi_cost, battery * 0.5, battery * 0.1, battery * 0.8, 0.39]))


@njit(cache=True)
def first_gap(plug, taxi, t, length, book, booked):
    """Earliest time from t at which the plug is free for `length` minutes, ignoring this taxi's own booking."""
    for k in range(booked[plug]):
        if book[plug, k, 2] == taxi: continue
        if book[plug, k, 0] >= t + length - 1e-9: break
        t = max(t, book[plug, k, 1])
    return t


@njit(cache=True)
def evaluate(route, taxi, policy, miles, minutes, ready, late, service, trip_miles, fare, plug_site, fee, free_kwh, par, book, booked):
    """Best profit of a fixed trip order, before the taxi's fixed cost, over every charging position and plug.

    Returns profit, position, plug, charge start and charge end. Infeasible routes return -1e9.
    """
    start, end, kwh_mile, rate, share, run_cost, wait_cost, _, first, low, high, price = par
    n, size, none = len(miles) - 1 - len(fee), len(route), (-1e9, -1, -1, 0.0, 0.0)
    begin, finish, waited, driven = np.empty(size), np.empty(size + 1), np.zeros(size + 1), np.zeros(size + 1)
    last, t, revenue = n, start, 0.0
    finish[size] = start
    for k in range(size):
        i = route[k]
        begin[k] = max(t + minutes[last, i], ready[i])
        if begin[k] > late[i] + 1e-9: return none
        t = finish[k] = begin[k] + service[i]
        waited[k + 1] = waited[k] + begin[k] - ready[i]
        driven[k + 1] = driven[k] + miles[last, i] + trip_miles[i]
        revenue += fare[i]
        last = i
    total = driven[size] + miles[last, n]
    if t + minutes[last, n] > end + 1e-9: return none
    if policy == 0: return revenue - run_cost * total - wait_cost * waited[size], -1, -1, 0.0, 0.0
    best = none
    for k in range(size if policy == 2 else 0, size + 1):
        before, after = route[k - 1] if k > 0 else n, route[k] if k < size else n
        leave, limit = finish[k - 1] if k > 0 else start, late[after] if k < size else end
        for plug in range(len(plug_site)):
            site = plug_site[plug]
            stop = n + 1 + site
            distance = total - miles[before, after] + miles[before, stop] + miles[stop, after]
            energy = share * kwh_mile * distance
            level = first - kwh_mile * (driven[k] + miles[before, stop])
            if level < low or level + energy > high or first - (1 - share) * kwh_mile * distance < low: continue
            latest = limit - minutes[stop, after] - energy / rate
            t = leave + minutes[before, stop]
            if t > latest: continue
            plugged = first_gap(plug, taxi, t, energy / rate, book, booked)
            if plugged > latest: continue
            t, last, wait, ok = plugged + energy / rate, stop, waited[k], True
            for m in range(k, size):
                i = route[m]
                t = max(t + minutes[last, i], ready[i])
                if t > late[i] + 1e-9:
                    ok = False
                    break
                wait += t - ready[i]
                if t <= begin[m] + 1e-9:  # back on the original schedule
                    wait += waited[size] - waited[m + 1]
                    t, last = finish[size - 1], route[size - 1]
                    break
                t += service[i]
                last = i
            if not ok or t + minutes[last, n] > end + 1e-9: continue
            profit = revenue - run_cost * distance - wait_cost * wait - fee[site] - price * max(energy - free_kwh[site], 0.0)
            if profit > best[0]: best = (profit, k, plug, plugged, plugged + energy / rate)
    return best


@njit(cache=True)
def release(taxi, plug, book, booked):
    if plug < 0: return
    for k in range(booked[plug]):
        if book[plug, k, 2] == taxi:
            book[plug, k:booked[plug] - 1] = book[plug, k + 1:booked[plug]].copy()
            booked[plug] -= 1
            return


@njit(cache=True)
def reserve(taxi, plug, t0, t1, book, booked):
    if plug < 0: return
    k = booked[plug]
    while k > 0 and book[plug, k - 1, 0] > t0:
        book[plug, k] = book[plug, k - 1]
        k -= 1
    book[plug, k, 0], book[plug, k, 1], book[plug, k, 2] = t0, t1, taxi
    booked[plug] += 1


@njit(cache=True)
def alns(seed, rounds, policy, taxis, open_first, most, hot, cold, miles, minutes, ready, late, service, trip_miles, fare, x, y, plug_site, fee, free_kwh, par):
    """Adaptive large neighborhood search. Round 0 builds a plan from nothing, later rounds destroy and repair it."""
    np.random.seed(seed)
    data = (miles, minutes, ready, late, service, trip_miles, fare, plug_site, fee, free_kwh, par)
    n, taxi_cost, width = len(miles) - 1 - len(fee), par[7], 60
    opening = -fee.min() if policy > 0 else 0.0  # an empty taxi starts here, so the charging fee does not block its first trip
    routes, sizes = np.zeros((taxis, width), np.int64), np.zeros(taxis, np.int64)
    book, booked = np.zeros((len(plug_site), taxis + 1, 3)), np.zeros(len(plug_site), np.int64)
    profit, stops = np.zeros(taxis), np.full((taxis, 4), -1.0)  # stops: position, plug, start, end
    served = np.zeros(n, np.bool_)
    touched = np.zeros(taxis, np.bool_)
    weights = np.ones((2, 6))
    value = best_value = -1e18
    best_routes, best_sizes, best_stops = routes.copy(), sizes.copy(), stops.copy()
    history = np.empty(rounds)
    gain, place, known = np.full((n, taxis), -1e9), np.zeros((n, taxis), np.int64), np.zeros((n, taxis), np.bool_)  # best insertion of trip i in route r, kept between rounds
    for step in range(rounds):
        old = (routes.copy(), sizes.copy(), profit.copy(), stops.copy(), served.copy(), book.copy(), booked.copy(), gain.copy(), place.copy(), known.copy())
        destroy = np.searchsorted(np.cumsum(weights[0]), np.random.random() * weights[0].sum())
        repair = np.searchsorted(np.cumsum(weights[1, :2]), np.random.random() * weights[1, :2].sum())
        out = np.zeros(n, np.bool_)
        if step > 0:
            touched[:] = False
            inside = np.flatnonzero(served)
            if len(inside):
                amount = np.random.randint(1, max(2, min(most, len(inside) // 3)) + 1)
                if destroy == 0:  # random trips
                    out[np.random.choice(inside, amount, False)] = True
                elif destroy == 1:  # trips that add the least profit
                    score = np.full(n, 1e18)
                    for r in range(taxis):
                        for k in range(sizes[r]):
                            rest = np.concatenate((routes[r, :k], routes[r, k + 1:sizes[r]]))
                            keep = evaluate(rest, r, policy, *data, book, booked)[0] if len(rest) else 0.0
                            score[routes[r, k]] = (profit[r] - keep) * (0.5 + np.random.random())
                    out[np.argsort(score)[:amount]] = True
                elif destroy == 2:  # trips close in time and place
                    i = inside[np.random.randint(len(inside))]
                    score = np.abs(ready[:n] - ready[i]) / 10 + np.sqrt((x[:n] - x[i]) ** 2 + (y[:n] - y[i]) ** 2)
                    score = np.where(served, score * (0.5 + np.random.random(n)), 1e18)
                    out[np.argsort(score)[:amount]] = True
                elif destroy == 3:  # one to three whole routes
                    used = np.flatnonzero(sizes)
                    for r in used[np.random.permutation(len(used))[:np.random.randint(1, 4)]]: out[routes[r, :sizes[r]]] = True
                elif destroy == 4:  # taxis charging at about the same time: free their plugs and the trips around the stop
                    used = np.flatnonzero(sizes)
                    moment = stops[used[np.random.randint(len(used))], 2]
                    for r in used:
                        if stops[r, 1] >= 0 and abs(stops[r, 2] - moment) < 45 and np.random.random() < 0.6:
                            touched[r] = True
                            k = int(stops[r, 0])
                            out[routes[r, max(k - 1, 0):min(k + 1, sizes[r])]] = True
                else:  # two taxis swap the rest of their shifts at the best place found
                    used = np.flatnonzero(sizes)
                    a = used[np.random.randint(len(used))]
                    cut = np.random.randint(sizes[a] + 1)
                    head, tail = routes[a, :cut].copy(), routes[a, cut:sizes[a]].copy()
                    release(a, int(stops[a, 1]), book, booked)
                    top, other, spot = -1e8, -1, 0
                    for b in used:
                        if b == a: continue
                        release(b, int(stops[b, 1]), book, booked)
                        for k in range(sizes[b] + 1):
                            if cut > 0 and k < sizes[b] and ready[head[-1]] + service[head[-1]] + minutes[head[-1], routes[b, k]] > late[routes[b, k]]: continue
                            if k > 0 and len(tail) and ready[routes[b, k - 1]] + service[routes[b, k - 1]] + minutes[routes[b, k - 1], tail[0]] > late[tail[0]]: break
                            one, two = np.concatenate((head, routes[b, k:sizes[b]])), np.concatenate((routes[b, :k], tail))
                            if max(len(one), len(two)) >= width: continue
                            total = -profit[a] - profit[b] + np.random.exponential(3.0)
                            if len(one): total += evaluate(one, a, policy, *data, book, booked)[0]
                            else: total += taxi_cost
                            if len(two): total += evaluate(two, b, policy, *data, book, booked)[0]
                            else: total += taxi_cost
                            if total > top and not (len(one) == sizes[a] and cut == sizes[a]) and not (len(two) == sizes[a] and cut == 0): top, other, spot = total, b, k
                        reserve(b, int(stops[b, 1]), stops[b, 2], stops[b, 3], book, booked)
                    reserve(a, int(stops[a, 1]), stops[a, 2], stops[a, 3], book, booked)
                    if other >= 0:
                        one, two = np.concatenate((head, routes[other, spot:sizes[other]])), np.concatenate((routes[other, :spot], tail))
                        routes[a, :len(one)], sizes[a], routes[other, :len(two)], sizes[other] = one, len(one), two, len(two)
                        touched[a] = touched[other] = True
        for r in range(taxis):
            keep = [routes[r, k] for k in range(sizes[r]) if not out[routes[r, k]]]
            if len(keep) < sizes[r]:
                touched[r] = True
                sizes[r] = len(keep)
                for k in range(len(keep)): routes[r, k] = keep[k]
            if touched[r]: release(r, int(stops[r, 1]), book, booked)
        served &= ~out
        changed = np.flatnonzero(touched)
        for r in changed[np.random.permutation(len(changed))]:  # book charging again, dropping trips if a route no longer fits
            while True:
                found = evaluate(routes[r, :sizes[r]], r, policy, *data, book, booked) if sizes[r] else (0.0, -1, -1, 0.0, 0.0)
                if found[0] > -1e8: break
                k = np.random.randint(sizes[r])
                served[routes[r, k]] = False
                routes[r, k:sizes[r] - 1] = routes[r, k + 1:sizes[r]].copy()
                sizes[r] -= 1
            profit[r] = found[0]
            stops[r, 0], stops[r, 1], stops[r, 2], stops[r, 3] = found[1:]
            reserve(r, found[2], found[3], found[4], book, booked)

        # Repair: insert every waiting trip that adds profit, by best profit or by regret.
        allowed = sizes > 0
        for r in np.flatnonzero(sizes == 0):
            if (step == 0 and r < open_first) or taxi_cost == 0 or np.random.random() < (0.5 if touched[r] else 0.02): allowed[r] = True
        bank = np.flatnonzero(~served & (np.random.random(n) > 0.03))  # hold back a few, since a profitable trip can block a better one
        for r in changed: known[:, r] = False
        for i in np.flatnonzero(out): known[i] = False
        if np.random.random() < 0.02: known[:] = False  # bookings of other taxis may have moved
        refresh = allowed.copy()
        while len(bank):
            for r in np.flatnonzero(refresh):
                row, size = routes[r], sizes[r]
                done, t, last = np.empty(size + 1), par[0], n  # earliest finish of each trip without charging, to skip hopeless spots
                for k in range(size):
                    t = max(t + minutes[last, row[k]], ready[row[k]]) + service[row[k]]
                    done[k], last = t, row[k]
                for i in bank:
                    if known[i, r]: continue
                    gain[i, r], known[i, r] = -1e9, True
                    if size + 1 >= width: continue
                    for k in range(size + 1):
                        t = max(done[k - 1] + minutes[row[k - 1], i] if k > 0 else par[0] + minutes[n, i], ready[i])
                        if t > late[i]: break
                        if t + service[i] + (minutes[i, row[k]] if k < size else minutes[i, n]) > (late[row[k]] if k < size else par[1]): continue
                        trial = np.empty(size + 1, np.int64)
                        trial[:k], trial[k], trial[k + 1:] = row[:k], i, row[k:size]
                        extra = evaluate(trial, r, policy, *data, book, booked)[0] - (profit[r] if size else opening)
                        if extra > gain[i, r]: gain[i, r], place[i, r] = extra, k
            refresh[:] = False
            open_routes = np.flatnonzero(allowed)
            pick, top = -1, -1e9
            for i in bank:
                first = second = -1e9
                for r in open_routes:
                    if gain[i, r] > first: first, second = gain[i, r], first
                    elif gain[i, r] > second: second = gain[i, r]
                if first <= 1e-6: continue
                score = first if repair == 0 else first + min(first - second, 50.0)
                if score > top: pick, top = i, score
            if pick < 0: break
            r = open_routes[np.argmax(gain[pick][open_routes])]
            k, size = place[pick, r], sizes[r]
            trial = np.empty(size + 1, np.int64)
            trial[:k], trial[k], trial[k + 1:] = routes[r, :k], pick, routes[r, k:size]
            found = evaluate(trial, r, policy, *data, book, booked)
            if found[0] - (profit[r] if size else opening) < gain[pick, r] - 1e-6:  # another taxi took the plug since this was computed
                refresh[r] = True
                known[:, r] = False
                continue
            release(r, int(stops[r, 1]), book, booked)
            routes[r, :size + 1] = trial
            sizes[r] += 1
            profit[r] = found[0]
            stops[r, 0], stops[r, 1], stops[r, 2], stops[r, 3] = found[1:]
            reserve(r, found[2], found[3], found[4], book, booked)
            served[pick] = True
            bank = bank[bank != pick]
            refresh[r] = True
            known[:, r] = False

        # Accept by simulated annealing and reward the rules that worked.
        new = profit.sum() - taxi_cost * (sizes > 0).sum()
        heat = hot * (cold / hot) ** (step / rounds)
        reward = 0.2
        if new > best_value + 1e-6:
            best_value, reward = new, 5.0
            best_routes, best_sizes, best_stops = routes.copy(), sizes.copy(), stops.copy()
        elif new > value + 1e-6: reward = 2.0
        moved = abs(new - value) > 1e-6
        if new > value or np.random.random() < np.exp((new - value) / heat):
            value = new
            if moved: reward = max(reward, 1.0)
        else: routes, sizes, profit, stops, served, book, booked, gain, place, known = old
        weights[0, destroy] = 0.98 * weights[0, destroy] + 0.02 * reward
        weights[1, repair] = 0.98 * weights[1, repair] + 0.02 * reward
        history[step] = best_value
    return best_value, best_routes, best_sizes, best_stops, history, weights


def solve(case, policy, rounds, seed=0, most=12, hot=20.0):
    """Run the search and return the plan as a list of (trips, charging stop) pairs."""
    value, routes, sizes, stops, history, weights = alns(seed, rounds, policy, case.taxis, max(1, case.n // 16), most, hot, 0.5, case.miles, case.minutes, case.ready, case.late, case.service, case.trip_miles, case.fare, case.x, case.y, case.plug_site, case.fee, case.free_kwh, case.par)
    plan = [(list(map(int, routes[r, :sizes[r]])), tuple(map(float, stops[r]))) for r in range(case.taxis) if sizes[r]]
    return SimpleNamespace(value=value, plan=plan, history=history, weights=weights)


def run(job):
    """One full search in its own process. `job` holds day, policy, rounds, seed and any change to the instance; unknown keys are labels."""
    trips, sites, speed = pd.read_csv("instances/trips.csv"), pd.read_csv("instances/sites.csv"), pd.read_csv("instances/speed.csv", index_col="hour")
    sites = job.get("sites", sites)
    if "chargers" in job: sites = sites.assign(free_chargers=job["chargers"])
    changes = {k: v for k, v in job.items() if k in instance.__code__.co_varnames[3:instance.__code__.co_argcount]}
    case = instance(trips[trips.day == job["day"]], sites, speed, **changes)
    found = solve(case, job["policy"], job["rounds"], job["seed"])
    figures = check(case, found.plan)
    assert abs(figures["profit"] - found.value) < 1e-4
    return {**job, **figures, "plan": found.plan, "history": found.history[1999::2000], "weights": found.weights}


def check(case, plan):
    """Replay a plan step by step, independently of `evaluate`. Assert every constraint and return its key figures."""
    start, end, kwh_mile, rate, share, run_cost, wait_cost, taxi_cost, first, low, high, price = case.par
    n, seen, bookings, out = case.n, set(), [], dict(profit=0.0, trips=0, taxis=len(plan), fares=0.0, trip_miles=0.0, empty_miles=0.0, waiting=0.0, kwh=0.0, queue=0.0, charging=0.0)
    for trips, (position, plug, plugged, unplugged) in plan:
        path = list(trips)
        if plug >= 0: path.insert(int(position), n + 1 + case.plug_site[int(plug)])
        t, level, last, used = start, first, n, 0.0
        for i in path + [n]:
            t += case.minutes[last, i]
            level -= kwh_mile * case.miles[last, i]
            used += kwh_mile * case.miles[last, i]
            out["empty_miles"] += case.miles[last, i]
            if i < n:
                assert i not in seen
                seen.add(i)
                t = max(t, case.ready[i])
                assert t <= case.late[i] + 1e-6
                out["profit"] += case.fare[i] - wait_cost * (t - case.ready[i])
                out["waiting"] += t - case.ready[i]
                out["fares"] += case.fare[i]
                t += case.service[i]
                level -= kwh_mile * case.trip_miles[i]
                used += kwh_mile * case.trip_miles[i]
                out["trip_miles"] += case.trip_miles[i]
                out["trips"] += 1
            elif i > n:
                assert t <= plugged + 1e-6 and level >= low - 1e-6
                bookings.append((int(plug), plugged, unplugged))
                kwh = (unplugged - plugged) * rate
                out["queue"] += plugged - t
                out["charging"] += unplugged - plugged
                out["kwh"] += kwh
                level += kwh
                assert level <= high + 1e-6
                out["profit"] -= case.fee[i - n - 1] + price * max(kwh - case.free_kwh[i - n - 1], 0)
                t = unplugged
            last = i
        assert t <= end + 1e-6
        if plug >= 0: assert level >= first - (1 - share) * used - 1e-6 and level >= low - 1e-6
        out["profit"] -= taxi_cost
    bookings.sort()
    for a, b in zip(bookings, bookings[1:]): assert a[0] != b[0] or a[2] <= b[1] + 1e-6
    out["profit"] -= run_cost * (out["trip_miles"] + out["empty_miles"])
    return out


def practice(case, taxis, stop):
    """Current practice: the nearest taxi that can make it takes each trip in order of appearance; at `stop` everyone goes to charge and queues.

    Idle taxis are assumed to have moved toward the next pickup already, which flatters this policy.
    """
    start, end, kwh_mile, rate, *_ = case.par
    n, place, free_at, trips = case.n, np.full(taxis, case.n), np.full(taxis, float(start)), [[] for _ in range(taxis)]
    for i in range(n):
        if case.ready[i] >= stop: break
        arrive = np.maximum(free_at + case.minutes[place, i], case.ready[i])
        able = arrive <= case.late[i]
        if not able.any(): continue
        r = np.flatnonzero(able)[np.argmin(case.miles[place[able], i])]
        trips[r].append(i)
        place[r], free_at[r] = i, arrive[r] + case.service[i]
    plug_free, plan, back = np.full(len(case.plug_site), float(start)), [], []
    for r in np.argsort(free_at):
        if not trips[r]: continue
        path = [n] + trips[r]
        driven = sum(case.miles[a, b] for a, b in zip(path, path[1:])) + case.trip_miles[trips[r]].sum()
        options = []
        for plug, site in enumerate(case.plug_site):
            stop_node = n + 1 + site
            minutes = (driven + case.miles[path[-1], stop_node] + case.miles[stop_node, n]) * kwh_mile / rate
            plugged = max(free_at[r] + case.minutes[path[-1], stop_node], plug_free[plug])
            options.append((plugged + minutes + case.minutes[stop_node, n], plug, plugged, plugged + minutes))
        done, plug, plugged, unplugged = min(options)
        plug_free[plug] = unplugged
        plan.append((trips[r], (len(trips[r]), plug, plugged, unplugged)))
        back.append(done)
    return plan, np.array(back)


@njit(cache=True)
def best_routes(prize, miles, minutes, ready, late, service, par, step=0.25):
    """Most valuable route ending at each trip, given a prize per trip. Start times are rounded down to `step`, so values are never too low."""
    start, end, run_cost, wait_cost = par[0], par[1], par[5], par[6]
    n, bins = len(prize), int((late[0] - ready[0]) / step) + 1
    value, before = np.full((n, bins), -1e9), np.full((n, bins), -1, np.int64)
    depot = len(prize)
    for j in range(n):
        t = max(start + minutes[depot, j], ready[j])
        if t <= late[j]: value[j, int((t - ready[j]) / step)] = prize[j] - run_cost * miles[depot, j] - wait_cost * (t - ready[j])
    first = 0
    for now in np.arange(start, end, 2.0):  # every move takes over two minutes, so this order is safe
        while first < n and late[first] < now: first += 1
        for i in range(first, n):
            if ready[i] >= now + 2: break
            top = -1e9
            for b in range(bins):
                t = ready[i] + b * step
                if value[i, b] <= top: continue
                top = value[i, b]
                if t < now or t >= now + 2: continue
                for j in range(first, n):
                    arrive = t + service[i] + minutes[i, j]
                    if j == i or arrive > late[j]: continue
                    c = int(max(arrive - ready[j], 0.0) / step)
                    v = top + prize[j] - run_cost * miles[i, j] - wait_cost * c * step
                    if v > value[j, c]: value[j, c], before[j, c] = v, i * bins + b
    final, where = np.full(n, -1e9), np.zeros(n, np.int64)
    for i in range(n):
        for b in range(bins):
            if ready[i] + b * step + service[i] + minutes[i, depot] <= end and value[i, b] - run_cost * miles[i, depot] > final[i]: final[i], where[i] = value[i, b] - run_cost * miles[i, depot], i * bins + b
    return final, where, before


def ceiling(case, plan, fixed):
    """Upper bound on profit by column generation, ignoring charging time, detours and queues. `fixed` is the least cost of using a taxi."""
    n, gross = case.n, case.fare[:case.n] - case.par[5] * case.trip_miles[:case.n]
    lp = highspy.Highs()
    lp.setOptionValue("output_flag", False)
    lp.changeObjectiveSense(highspy.ObjSense.kMaximize)
    for _ in range(n): lp.addRow(-highspy.kHighsInf, 1, 0, [], [])
    lp.addRow(-highspy.kHighsInf, case.taxis, 0, [], [])
    def add(worth, trips):
        rows, times = np.unique(trips, return_counts=True)
        lp.addCol(worth, 0, highspy.kHighsInf, len(rows) + 1, np.r_[rows, n].astype(np.int32), np.r_[times, 1].astype(float))
    for i in range(n): add(0.0, [i])
    for trips, _ in plan:
        path = [n] + trips + [n]
        add(gross[trips].sum() - case.par[5] * sum(case.miles[a, b] for a, b in zip(path, path[1:])) - fixed, trips)
    bound, center = np.inf, np.zeros(n)
    for step in range(2000):
        lp.run()
        dual, total = np.array(lp.getSolution().row_dual), lp.getInfo().objective_function_value
        price = 0.85 * center + 0.15 * dual[:n]  # smoothed prices converge much faster
        value, where, before = best_routes(gross - price, case.miles, case.minutes, case.ready, case.late, case.service, case.par)
        limit = price.sum() + case.taxis * max((value - fixed).max(), 0)  # valid for any non-negative prices
        if limit < bound: bound, center = limit, price
        if bound - total < 0.002 * total: break
        if step % 10 == 9:  # drop columns that are far from useful
            idle = np.flatnonzero(np.array(lp.getSolution().col_dual) < -30).astype(np.int32)
            if len(idle): lp.deleteCols(len(idle), idle)
        bins = before.shape[1]
        for i in np.argsort(-value)[:100]:
            trips, state = [], where[i]
            while state >= 0:
                trips.append(state // bins)
                state = before[state // bins, state % bins]
            worth = value[i] - fixed + price[trips].sum()
            if worth - dual[trips].sum() - dual[n] > 1e-4: add(worth, trips)
    return bound
