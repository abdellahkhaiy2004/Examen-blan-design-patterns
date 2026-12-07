package ma.enset.neuralnetwork.activation.legacy;

/** Ancienne fonction seuil (Heaviside) : 1 si la valeur dépasse le seuil, 0 sinon. */
public class LegacyStepFunction implements LegacyActivationFunction {

    private final float threshold;

    public LegacyStepFunction(float threshold) {
        this.threshold = threshold;
    }

    @Override
    public float evaluate(float value) {
        return value >= threshold ? 1f : 0f;
    }

    @Override
    public float slope(float value) {
        return 0f;
    }

    @Override
    public String getLabel() {
        return "OLD_STEP(" + threshold + ")";
    }
}
