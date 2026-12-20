def predict_single(penguin, dv, sc, model, inv_species_map):
    x = dv.transform([penguin])
    x_std = sc.transform(x)
    y_pred_class = int(model.predict(x_std)[0])
    y_pred_proba = float(model.predict_proba(x_std)[0][y_pred_class])
    return inv_species_map[y_pred_class], y_pred_proba