package ma.enset.neuralnetwork.network;

import ma.enset.neuralnetwork.layer.Layer;
import ma.enset.neuralnetwork.training.TrainingReport;

/** Entraînement en cours : toute autre opération est refusée. */
public class TrainingState implements NetworkState {

    @Override
    public String name() {
        return "TRAINING";
    }

    @Override
    public void addLayer(NeuralNetwork network, Layer layer) {
        throw busy("addLayer");
    }

    @Override
    public TrainingReport train(NeuralNetwork network, double[][] inputs, double[][] targets, int epochs) {
        throw busy("train");
    }

    @Override
    public double[] predict(NeuralNetwork network, double[] input) {
        throw busy("predict");
    }

    @Override
    public void reset(NeuralNetwork network) {
        throw busy("reset");
    }

    @Override
    public boolean allowsConfiguration() {
        return false;
    }

    private IllegalStateException busy(String operation) {
        return new IllegalStateException(operation + "() impossible : entraînement en cours (état TRAINING)");
    }
}
