def quote(state, model_a, model_b, inventory, params) -> tuple[d_bid, d_ask]:
    """À chaque event, retourne les distances de quote optimales."""
    
    EVs_bid = []
    EVs_ask = []
    
    for d in [0.01, 0.02, 0.03, 0.05, 0.10]:
        p_b = model_a.predict_proba_bid(state, d)
        p_a = model_a.predict_proba_ask(state, d)
        mu_b = model_b.predict_bid(state, d)
        mu_a = model_b.predict_ask(state, d)
        
        # Convention de signe : pour le bid, markout positif = gain
        # Pour l'ask, markout positif = perte (donc soustrait)
        EVs_bid.append(p_b * (d + mu_b))
        EVs_ask.append(p_a * (d - mu_a))
    
    # Pénalité d'inventaire — décourage d'accumuler des positions
    inventory_penalty_bid = params.phi * inventory  # si long, plus cher d'acheter
    inventory_penalty_ask = -params.phi * inventory # si long, plus rentable de vendre
    
    EVs_bid = [ev - inventory_penalty_bid for ev in EVs_bid]
    EVs_ask = [ev + inventory_penalty_ask for ev in EVs_ask]
    
    d_bid = D[argmax(EVs_bid)]
    d_ask = D[argmax(EVs_ask)]
    return d_bid, d_ask