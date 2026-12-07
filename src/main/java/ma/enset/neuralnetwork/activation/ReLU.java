package ma.enset.neuralnetwork.activation;

/** f(x) = max(0, x) */
public class ReLU implements ActivationFunction {

    @Override
    public double apply(double x) {
        return Math.max(0, x);
    }

    @Override
    public double derivative(double x) {
        return x > 0 ? 1.0 : 0.0;
    }

    @Override
    public String name() {
        return "ReLU";
    }
}
