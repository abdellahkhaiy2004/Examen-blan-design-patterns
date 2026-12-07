package ma.enset.neuralnetwork.core;

import ma.enset.neuralnetwork.visitor.NetworkVisitor;

/** Connexion orientée entre deux neurones, définie par son poids W compris entre 0 et 1. */
public class Connection {

    public static final double MIN_WEIGHT = 0.0;
    public static final double MAX_WEIGHT = 1.0;

    private final Neuron source;
    private final Neuron destination;
    private double weight;

    public Connection(Neuron source, Neuron destination, double weight) {
        if (weight < MIN_WEIGHT || weight > MAX_WEIGHT) {
            throw new IllegalArgumentException("Le poids W doit être compris entre 0 et 1 : " + weight);
        }
        this.source = source;
        this.destination = destination;
        this.weight = weight;
    }

    /** Relie source et destination et enregistre la connexion des deux côtés. */
    public static Connection link(Neuron source, Neuron destination, double weight) {
        Connection connection = new Connection(source, destination, weight);
        source.addOutgoing(connection);
        destination.addIncoming(connection);
        return connection;
    }

    public Neuron getSource() {
        return source;
    }

    public Neuron getDestination() {
        return destination;
    }

    public double getWeight() {
        return weight;
    }

    /** Pendant l'apprentissage, le poids reste borné dans [0, 1] comme l'exige l'énoncé. */
    public void setWeight(double weight) {
        this.weight = Math.max(MIN_WEIGHT, Math.min(MAX_WEIGHT, weight));
    }

    public void accept(NetworkVisitor visitor) {
        visitor.visitConnection(this);
    }

    @Override
    public String toString() {
        return source.getId() + " -(" + String.format("%.3f", weight) + ")-> " + destination.getId();
    }
}
