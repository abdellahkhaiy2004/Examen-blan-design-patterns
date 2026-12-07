package ma.enset.neuralnetwork.init;

import java.util.Random;

/** Poids aléatoires uniformes dans [0, 1], biais aléatoires dans [-0.5, 0.5]. */
public class RandomWeightInitializer implements WeightInitializer {

    private final Random random;

    public RandomWeightInitializer(long seed) {
        this.random = new Random(seed);
    }

    @Override
    public double nextWeight() {
        return random.nextDouble();
    }

    @Override
    public double nextBias() {
        return random.nextDouble() - 0.5;
    }
}
