import pickle
from flask import Flask, jsonify, request
from penguins_predict_service import predict_single

app = Flask('penguins-predict')

with open('models/penguins-logreg.pck', 'rb') as f:
    dv_lr, sc_lr, model_lr, map_lr = pickle.load(f)

with open('models/penguins-svm.pck', 'rb') as f:
    dv_svm, sc_svm, model_svm, map_svm = pickle.load(f)

with open('models/penguins-tree.pck', 'rb') as f:
    dv_tree, sc_tree, model_tree, map_tree = pickle.load(f)

with open('models/penguins-knn.pck', 'rb') as f:
    dv_knn, sc_knn, model_knn, map_knn = pickle.load(f)


def handle_prediction(dv, sc, model, inv_map):
    penguin = request.get_json()
    species, probability = predict_single(penguin, dv, sc, model, inv_map)
    return jsonify({
        'species': str(species),
        'probability': float(probability),
    })


@app.route('/predict/logreg', methods=['POST'])
def predict_logreg():
    return handle_prediction(dv_lr, sc_lr, model_lr, map_lr)


@app.route('/predict/svm', methods=['POST'])
def predict_svm():
    return handle_prediction(dv_svm, sc_svm, model_svm, map_svm)


@app.route('/predict/tree', methods=['POST'])
def predict_tree():
    return handle_prediction(dv_tree, sc_tree, model_tree, map_tree)


@app.route('/predict/knn', methods=['POST'])
def predict_knn():
    return handle_prediction(dv_knn, sc_knn, model_knn, map_knn)


if __name__ == '__main__':
    app.run(debug=True, port=8000)