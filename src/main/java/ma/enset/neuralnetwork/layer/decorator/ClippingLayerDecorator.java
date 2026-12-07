package ma.enset.neuralnetwork.layer.decorator;

import ma.enset.neuralnetwork.core.Neuron;
import ma.enset.neuralnetwork.layer.Layer;

import java.util.List;

/**
 * Borne les sorties de la couche dans [min, max]. Les valeurs bornées sont réécrites
 * dans les neurones afin que la couche suivante les reçoive via les connexions.
 */
public class ClippingLayerDecorator extends LayerDecorator {

    private final double min;
    private final double max;

    public ClippingLayerDecorator(Layer wrapped, double min, double max) {
        super(wrapped);
        if (min > max) {
            throw new IllegalArgumentException("min > max");
        }
        this.min = min;
        this.max = max;
    }

    @Override
    public double[] forward(double[] input) {
        double[] out = super.forward(input);
        List<Neuron> neurons = getNeurons();
        for (int i = 0; i < out.length; i++) {
            out[i] = Math.max(min, Math.min(max, out[i]));
            neurons.get(i).setOutput(out[i]);
        }
        return out;
    }

    @Override
    protected String feature() {
        return "Clipping[" + min + ", " + max + "]";
    }
}
