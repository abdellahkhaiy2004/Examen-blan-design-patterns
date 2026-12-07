package ma.enset.neuralnetwork.visitor;

import ma.enset.neuralnetwork.core.Connection;
import ma.enset.neuralnetwork.core.Neuron;
import ma.enset.neuralnetwork.layer.Layer;
import ma.enset.neuralnetwork.network.NeuralNetwork;

/** Produit un résumé du réseau : couches, neurones, connexions et nombre de paramètres. */
public class SummaryVisitor implements NetworkVisitor {

    private final StringBuilder report = new StringBuilder();
    private int layers;
    private int neurons;
    private int connections;
    private double weightSum;

    @Override
    public void visitNetwork(NeuralNetwork network) {
        report.append("Réseau '").append(network.getName()).append("' [")
                .append(network.getStateName()).append("]\n");
    }

    @Override
    public void visitLayer(Layer layer) {
        layers++;
        report.append("  - ").append(layer.describe()).append('\n');
    }

    @Override
    public void visitNeuron(Neuron neuron) {
        neurons++;
    }

    @Override
    public void visitConnection(Connection connection) {
        connections++;
        weightSum += connection.getWeight();
    }

    public int getLayers() {
        return layers;
    }

    public int getNeurons() {
        return neurons;
    }

    public int getConnections() {
        return connections;
    }

    /** Paramètres entraînables : un poids par connexion + un biais par neurone calculé. */
    public int getTrainableParameters(int inputNeurons) {
        return connections + (neurons - inputNeurons);
    }

    public String getReport() {
        double meanWeight = connections == 0 ? 0 : weightSum / connections;
        return report + String.format("  Total : %d couches, %d neurones, %d connexions, poids moyen %.3f",
                layers, neurons, connections, meanWeight);
    }
}
