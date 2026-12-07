package ma.enset.neuralnetwork.layer;

import ma.enset.neuralnetwork.activation.ActivationFunction;
import ma.enset.neuralnetwork.core.Neuron;

/**
 * Couche calculée (cachée ou de sortie) : chaque neurone calcule sa somme pondérée,
 * puis la fonction d'activation est appliquée neurone par neurone, ou sur toute la couche
 * quand la fonction est vectorielle (SoftMax).
 */
public abstract class DenseLayer extends AbstractLayer {

    protected DenseLayer(String name, LayerType type) {
        super(name, type);
    }

    @Override
    protected void compute(double[] input) {
        double[] sums = new double[neurons.size()];
        for (int i = 0; i < sums.length; i++) {
            sums[i] = neurons.get(i).computeSum();
        }
        ActivationFunction f = neurons.isEmpty() ? null : neurons.get(0).getActivationFunction();
        if (f != null && f.isVectorial()) {
            double[] out = f.apply(sums);
            for (int i = 0; i < out.length; i++) {
                neurons.get(i).setOutput(out[i]);
            }
        } else {
            for (Neuron n : neurons) {
                n.activate();
            }
        }
    }

    /** Change la stratégie d'activation de tous les neurones de la couche. */
    public void setActivationFunction(ActivationFunction f) {
        for (Neuron n : neurons) {
            n.setActivationFunction(f);
        }
    }
}
