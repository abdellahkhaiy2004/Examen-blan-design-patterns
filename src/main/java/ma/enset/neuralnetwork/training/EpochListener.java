package ma.enset.neuralnetwork.training;

@FunctionalInterface
public interface EpochListener {

    void onEpoch(int epoch, double loss);
}
