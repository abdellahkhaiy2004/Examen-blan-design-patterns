package ma.enset.neuralnetwork.layer;

import ma.enset.neuralnetwork.core.Neuron;
import ma.enset.neuralnetwork.visitor.NetworkVisitor;

import java.util.List;

/**
 * Component commun aux couches concrètes et aux décorateurs.
 */
public interface Layer {

    String getName();

    LayerType getType();

    List<Neuron> getNeurons();

    default int size() {
        return getNeurons().size();
    }

    /**
     * Propagation avant. Pour la couche d'entrée, input est le vecteur d'entrée du réseau ;
     * pour les autres, c'est la sortie de la couche précédente.
     */
    double[] forward(double[] input);

    /** Sorties actuelles des neurones de la couche. */
    default double[] getOutputs() {
        List<Neuron> neurons = getNeurons();
        double[] out = new double[neurons.size()];
        for (int i = 0; i < out.length; i++) {
            out[i] = neurons.get(i).getOutput();
        }
        return out;
    }

    /** Description de la couche, enrichie par chaque décorateur. */
    String describe();

    void accept(NetworkVisitor visitor);
}
