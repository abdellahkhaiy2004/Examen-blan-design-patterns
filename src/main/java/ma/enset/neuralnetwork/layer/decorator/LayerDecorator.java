package ma.enset.neuralnetwork.layer.decorator;

import ma.enset.neuralnetwork.core.Neuron;
import ma.enset.neuralnetwork.layer.Layer;
import ma.enset.neuralnetwork.layer.LayerType;
import ma.enset.neuralnetwork.visitor.NetworkVisitor;

import java.util.List;

/**
 * Decorator : ajoute dynamiquement des fonctionnalités à une couche sans modifier sa classe.
 * Les décorateurs peuvent être empilés dans n'importe quel ordre.
 */
public abstract class LayerDecorator implements Layer {

    protected final Layer wrapped;

    protected LayerDecorator(Layer wrapped) {
        this.wrapped = wrapped;
    }

    @Override
    public String getName() {
        return wrapped.getName();
    }

    @Override
    public LayerType getType() {
        return wrapped.getType();
    }

    @Override
    public List<Neuron> getNeurons() {
        return wrapped.getNeurons();
    }

    @Override
    public double[] forward(double[] input) {
        return wrapped.forward(input);
    }

    @Override
    public String describe() {
        return wrapped.describe() + " + " + feature();
    }

    /** Nom de la fonctionnalité ajoutée. */
    protected abstract String feature();

    @Override
    public void accept(NetworkVisitor visitor) {
        wrapped.accept(visitor);
    }

    public Layer getWrapped() {
        return wrapped;
    }

    @Override
    public String toString() {
        return describe();
    }
}
