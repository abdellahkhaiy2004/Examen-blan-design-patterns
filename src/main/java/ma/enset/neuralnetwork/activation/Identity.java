package ma.enset.neuralnetwork.activation;

/** f(x) = x */
public class Identity implements ActivationFunction {

    @Override
    public double apply(double x) {
        return x;
    }

    @Override
    public double derivative(double x) {
        return 1.0;
    }

    @Override
    public String name() {
        return "Identity";
    }
}
