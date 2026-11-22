"""Single-goal executor matching A's frozen Project 6 executor contract."""

ACTION_DELTAS = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}


def execute_plan(grid, plan):
    rows, cols = grid["rows"], grid["cols"]
    pos = tuple(grid["start"])
    goal = tuple(grid["goal"])
    obstacles = {tuple(p) for p in grid["obstacles"]}
    trace = [list(pos)]
    result = {"valid": True, "success": False, "first_error_step": None, "reason": None,
              "final_position": list(pos), "executed_steps": 0, "trace": trace,
              "goal_not_reached_step_convention": "len(plan) (0-based)"}
    for step, action in enumerate(plan):
        if action not in ACTION_DELTAS:
            result.update(valid=False, first_error_step=step, reason="invalid_action_token")
            break
        dr, dc = ACTION_DELTAS[action]
        nxt = (pos[0] + dr, pos[1] + dc)
        if not (0 <= nxt[0] < rows and 0 <= nxt[1] < cols):
            result.update(valid=False, first_error_step=step, reason="out_of_bounds")
            break
        if nxt in obstacles:
            result.update(valid=False, first_error_step=step, reason="obstacle_collision")
            break
        pos = nxt
        result["executed_steps"] += 1
        trace.append(list(pos))
    result["final_position"] = list(pos)
    if result["valid"] and pos == goal:
        result["success"] = True
    elif result["valid"]:
        result.update(first_error_step=len(plan), reason="goal_not_reached")
    return result
