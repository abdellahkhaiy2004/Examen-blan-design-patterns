package ma.enset.neuralnetwork.network;

import ma.enset.neuralnetwork.layer.Layer;
import ma.enset.neuralnetwork.training.TrainingReport;

/**
 * State : le comportement de addLayer, train et predict dépend de l'état du réseau
 * (Construction, Training, Trained).
 */
public interface NetworkState {

    String name();

    void addLayer(NeuralNetwork network, Layer layer);

    TrainingReport train(NeuralNetwork network, double[][] inputs, double[][] targets, int epochs);

    double[] predict(NeuralNetwork network, double[] input);

    void reset(NeuralNetwork network);

    /** Les couches peuvent-elles être décorées ou leur activation changée dans cet état ? */
    boolean allowsConfiguration();
}
