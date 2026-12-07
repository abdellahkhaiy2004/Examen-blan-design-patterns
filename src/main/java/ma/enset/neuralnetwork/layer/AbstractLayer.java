package ma.enset.neuralnetwork.layer;

import ma.enset.neuralnetwork.core.Neuron;
import ma.enset.neuralnetwork.visitor.NetworkVisitor;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/**
 * Template Method : forward() fixe l'algorithme (validation, calcul, sortie),
 * les sous-classes ne redéfinissent que l'étape compute().
 */
public abstract class AbstractLayer implements Layer {

    private final String name;
    private final LayerType type;
    protected final List<Neuron> neurons = new ArrayList<>();

    protected AbstractLayer(String name, LayerType type) {
        this.name = name;
        this.type = type;
    }

    public void addNeuron(Neuron neuron) {
        neurons.add(neuron);
    }

    @Override
    public final double[] forward(double[] input) {
        validate(input);
        compute(input);
        return getOutputs();
    }

    protected void validate(double[] input) {
        if (input == null) {
            throw new IllegalArgumentException("Entrée nulle pour la couche " + name);
        }
    }

    protected abstract void compute(double[] input);

    @Override
    public String getName() {
        return name;
    }

    @Override
    public LayerType getType() {
        return type;
    }

    @Override
    public List<Neuron> getNeurons() {
        return Collections.unmodifiableList(neurons);
    }

    @Override
    public String describe() {
        String activation = neurons.isEmpty() ? "-" : neurons.get(0).getActivationFunction().name();
        return type + " '" + name + "' (" + neurons.size() + " neurones, " + activation + ")";
    }

    @Override
    public void accept(NetworkVisitor visitor) {
        visitor.visitLayer(this);
        for (Neuron n : neurons) {
            n.accept(visitor);
        }
    }

    @Override
    public String toString() {
        return describe();
    }
}
