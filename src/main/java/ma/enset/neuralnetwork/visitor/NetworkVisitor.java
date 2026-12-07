package ma.enset.neuralnetwork.visitor;

import ma.enset.neuralnetwork.core.Connection;
import ma.enset.neuralnetwork.core.Neuron;
import ma.enset.neuralnetwork.layer.Layer;
import ma.enset.neuralnetwork.network.NeuralNetwork;

/**
 * Visitor : ajoute des opérations sur la structure du réseau (statistiques, export...)
 * sans modifier les classes NeuralNetwork, Layer, Neuron et Connection.
 */
public interface NetworkVisitor {

    void visitNetwork(NeuralNetwork network);

    void visitLayer(Layer layer);

    void visitNeuron(Neuron neuron);

    void visitConnection(Connection connection);
}
