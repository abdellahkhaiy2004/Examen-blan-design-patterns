package ma.enset.neuralnetwork.core;

import ma.enset.neuralnetwork.activation.ActivationFunction;
import ma.enset.neuralnetwork.visitor.NetworkVisitor;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/**
 * Neurone : calcule S = somme(Xi * Wi) + b à partir de ses connexions entrantes,
 * puis délègue le calcul de la sortie à sa fonction d'activation (Strategy).
 */
public class Neuron {

    private final String id;
    private double bias;
    private ActivationFunction activationFunction;
    private final List<Connection> incoming = new ArrayList<>();
    private final List<Connection> outgoing = new ArrayList<>();

    private double sum;
    private double output;
    private double delta;

    public Neuron(String id, ActivationFunction activationFunction, double bias) {
        this.id = id;
        this.activationFunction = activationFunction;
        this.bias = bias;
    }

    /** Neurone d'entrée : sa sortie est directement la donnée reçue. */
    public void setInput(double value) {
        this.sum = value;
        this.output = value;
    }

    /** S = somme des entrées pondérées par les poids des connexions + biais. */
    public double computeSum() {
        double s = bias;
        for (Connection c : incoming) {
            s += c.getWeight() * c.getSource().getOutput();
        }
        this.sum = s;
        return s;
    }

    /** Transmet S à la fonction d'activation et mémorise la sortie. */
    public double activate() {
        this.output = activationFunction.apply(sum);
        return output;
    }

    void addIncoming(Connection connection) {
        incoming.add(connection);
    }

    void addOutgoing(Connection connection) {
        outgoing.add(connection);
    }

    public void accept(NetworkVisitor visitor) {
        visitor.visitNeuron(this);
        for (Connection c : incoming) {
            c.accept(visitor);
        }
    }

    public String getId() {
        return id;
    }

    public double getBias() {
        return bias;
    }

    public void setBias(double bias) {
        this.bias = bias;
    }

    public ActivationFunction getActivationFunction() {
        return activationFunction;
    }

    /** Changement dynamique de stratégie d'activation. */
    public void setActivationFunction(ActivationFunction activationFunction) {
        this.activationFunction = activationFunction;
    }

    public List<Connection> getIncoming() {
        return Collections.unmodifiableList(incoming);
    }

    public List<Connection> getOutgoing() {
        return Collections.unmodifiableList(outgoing);
    }

    public double getSum() {
        return sum;
    }

    public double getOutput() {
        return output;
    }

    public void setOutput(double output) {
        this.output = output;
    }

    public double getDelta() {
        return delta;
    }

    public void setDelta(double delta) {
        this.delta = delta;
    }

    @Override
    public String toString() {
        return "Neuron[" + id + ", " + activationFunction.name() + ", b=" + String.format("%.3f", bias) + "]";
    }
}
