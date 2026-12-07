package ma.enset.neuralnetwork.network;

import ma.enset.neuralnetwork.layer.Layer;
import ma.enset.neuralnetwork.training.TrainingReport;

/** État initial : on construit l'architecture, la prédiction est interdite. */
public class ConstructionState implements NetworkState {

    @Override
    public String name() {
        return "CONSTRUCTION";
    }

    @Override
    public void addLayer(NeuralNetwork network, Layer layer) {
        network.doAddLayer(layer);
    }

    @Override
    public TrainingReport train(NeuralNetwork network, double[][] inputs, double[][] targets, int epochs) {
        network.validateArchitecture();
        return network.runTraining(inputs, targets, epochs);
    }

    @Override
    public double[] predict(NeuralNetwork network, double[] input) {
        throw new IllegalStateException("predict() impossible : le réseau n'est pas entraîné (état CONSTRUCTION)");
    }

    @Override
    public void reset(NeuralNetwork network) {
        // déjà en construction
    }

    @Override
    public boolean allowsConfiguration() {
        return true;
    }
}
