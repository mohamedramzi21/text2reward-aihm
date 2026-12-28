def compute_reward(state, action, next_state, info):
    progress = state["distance"] - next_state["distance"]
    delivery = 12.0 if info["reached_goal"] else 0.0
    impact = 1.5 if info["collision"] else 0.0
    return progress + delivery - impact - 0.15
