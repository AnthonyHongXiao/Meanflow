"""Load a frozen schedule for a specific evaluated checkpoint."""

import json


def load_schedule(path, method, model, digest, nfe):
    plan = json.loads(path.read_text())
    if plan["model"] != model or plan["checkpoint_sha256"] != digest:
        raise ValueError("The CoTJ plan does not match the evaluation checkpoint.")
    times = plan["schedules"][str(nfe)][method]
    if len(times) != nfe + 1 or times[0] != 1 or times[-1] != 0:
        raise ValueError("The CoTJ path must have the requested NFE and run from 1 to 0.")
    if any(t <= r for t, r in zip(times[:-1], times[1:])):
        raise ValueError("CoTJ times must be strictly decreasing.")
    return times
