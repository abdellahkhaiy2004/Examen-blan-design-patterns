package ma.enset.neuralnetwork.activation.legacy;

/** Ancienne implémentation de la tangente hyperbolique. */
public class LegacyTanhFunction implements LegacyActivationFunction {

    @Override
    public float evaluate(float value) {
        return (float) Math.tanh(value);
    }

    @Override
    public float slope(float value) {
        float t = evaluate(value);
        return 1 - t * t;
    }

    @Override
    public String getLabel() {
        return "OLD_TANH";
    }
}
