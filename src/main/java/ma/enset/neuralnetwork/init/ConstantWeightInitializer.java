package ma.enset.neuralnetwork.init;

/** Même poids et même biais pour toutes les connexions et tous les neurones. */
public class ConstantWeightInitializer implements WeightInitializer {

    private final double weight;
    private final double bias;

    public ConstantWeightInitializer(double weight, double bias) {
        if (weight < 0 || weight > 1) {
            throw new IllegalArgumentException("Le poids doit être compris entre 0 et 1");
        }
        this.weight = weight;
        this.bias = bias;
    }

    @Override
    public double nextWeight() {
        return weight;
    }

    @Override
    public double nextBias() {
        return bias;
    }
}
