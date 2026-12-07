package ma.enset.neuralnetwork.training;

public record TrainingReport(int epochs, double finalLoss, long durationMillis) {

    @Override
    public String toString() {
        return String.format("%d époques, erreur finale %.5f, %d ms", epochs, finalLoss, durationMillis);
    }
}
