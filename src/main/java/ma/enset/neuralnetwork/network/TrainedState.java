package ma.enset.neuralnetwork.network;

import ma.enset.neuralnetwork.layer.Layer;
import ma.enset.neuralnetwork.training.TrainingReport;

/** Réseau entraîné : la prédiction est autorisée, un nouvel entraînement aussi. */
public class TrainedState implements NetworkState {

    @Override
    public String name() {
        return "TRAINED";
    }

    @Override
    public void addLayer(NeuralNetwork network, Layer layer) {
        throw new IllegalStateException("addLayer() impossible : le réseau est entraîné, appelez reset() d'abord");
    }

    @Override
    public TrainingReport train(NeuralNetwork network, double[][] inputs, double[][] targets, int epochs) {
        return network.runTraining(inputs, targets, epochs);
    }

    @Override
    public double[] predict(NeuralNetwork network, double[] input) {
        return network.forward(input);
    }

    @Override
    public void reset(NeuralNetwork network) {
        network.changeState(new ConstructionState());
    }

    @Override
    public boolean allowsConfiguration() {
        return true;
    }
}
