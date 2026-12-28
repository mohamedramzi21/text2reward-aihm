def compute_reward(state, action, next_state, info):
    progress = state["smooth_cost"] - next_state["smooth_cost"]
    delivery = 12.0 if info["reached_goal"] else 0.0
    impact = 1.5 if info["collision"] else 0.0
    vibration = 4.0 if info["on_rough"] else 0.0
    return progress + delivery - impact - vibration - 0.15
