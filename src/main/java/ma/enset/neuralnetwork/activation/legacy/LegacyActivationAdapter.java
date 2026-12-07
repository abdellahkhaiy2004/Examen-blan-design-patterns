package ma.enset.neuralnetwork.activation.legacy;

import ma.enset.neuralnetwork.activation.ActivationFunction;

/**
 * Adapter (par composition) : rend une ancienne fonction d'activation utilisable
 * par les neurones, qui ne connaissent que l'interface ActivationFunction.
 */
public class LegacyActivationAdapter implements ActivationFunction {

    private final LegacyActivationFunction legacy;

    public LegacyActivationAdapter(LegacyActivationFunction legacy) {
        this.legacy = legacy;
    }

    @Override
    public double apply(double x) {
        return legacy.evaluate((float) x);
    }

    @Override
    public double derivative(double x) {
        return legacy.slope((float) x);
    }

    @Override
    public String name() {
        return "Legacy[" + legacy.getLabel() + "]";
    }

    public LegacyActivationFunction getAdaptee() {
        return legacy;
    }
}
