package ma.enset.neuralnetwork.training;

import ma.enset.neuralnetwork.SecuredTestSupport;
import ma.enset.neuralnetwork.builder.NeuralNetworkBuilder;
import ma.enset.neuralnetwork.init.RandomWeightInitializer;
import ma.enset.neuralnetwork.network.NeuralNetwork;
import ma.enset.neuralnetwork.observer.Dashboard;
import org.junit.jupiter.api.Test;

import java.io.ByteArrayOutputStream;
import java.io.PrintStream;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Remarque : les poids étant bornés dans [0, 1] (énoncé), une couche cachée Tanh, centrée sur 0,
 * apprend AND et OR de façon fiable, alors qu'une couche Sigmoid ne fournit que des contributions positives.
 */
class TrainingTest extends SecuredTestSupport {

    private static final double[][] X = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};

    private NeuralNetwork network(String activation) {
        return NeuralNetworkBuilder.create("logic").inputLayer(2).hiddenLayer(4, activation)
                .outputLayer(1, "sigmoid").weightInitializer(new RandomWeightInitializer(1))
                .trainingStrategy(new BackPropagationTrainer(0.5)).build();
    }

    private static void assertLearned(NeuralNetwork nn, double[][] y) {
        for (int i = 0; i < X.length; i++) {
            double out = nn.predict(X[i])[0];
            assertEquals(y[i][0] == 1, out > 0.5, "entrée " + java.util.Arrays.toString(X[i]) + " -> " + out);
        }
    }

    @Test
    void learnsLogicalOr() {
        double[][] y = {{0}, {1}, {1}, {1}};
        NeuralNetwork nn = network("tanh");
        TrainingReport report = nn.fit(X, y, 2000);
        assertLearned(nn, y);
        assertTrue(report.finalLoss() < 0.05, "erreur " + report.finalLoss());
    }

    @Test
    void learnsLogicalAnd() {
        double[][] y = {{0}, {0}, {0}, {1}};
        NeuralNetwork nn = network("tanh");
        nn.fit(X, y, 2000);
        assertLearned(nn, y);
    }

    @Test
    void lossDecreasesAndDashboardIsNotified() {
        double[][] y = {{0}, {1}, {1}, {1}};
        ByteArrayOutputStream buffer = new ByteArrayOutputStream();
        Dashboard dashboard = new Dashboard(new PrintStream(buffer), 100);
        NeuralNetwork nn = network("legacy-tanh");
        nn.subscribe(dashboard);
        nn.fit(X, y, 300);
        assertEquals(300, dashboard.getEpochs());
        assertTrue(dashboard.getLastLoss() < 0.05);
        assertEquals(2, dashboard.getTransitions().size());
        assertTrue(buffer.toString().contains("TRAINING -> TRAINED"));
    }

    @Test
    void trainingStrategyIsInterchangeable() {
        double[][] y = {{0}, {1}, {1}, {1}};
        NeuralNetwork nn = network("sigmoid");
        TrainingStrategy fixed = new TrainingStrategy() {
            public TrainingReport train(java.util.List<ma.enset.neuralnetwork.layer.Layer> layers,
                                        java.util.function.Function<double[], double[]> forward,
                                        double[][] inputs, double[][] targets, int epochs, EpochListener l) {
                return new TrainingReport(epochs, 0.0, 0);
            }

            public String name() {
                return "NoOp";
            }
        };
        nn.setTrainingStrategy(fixed);
        assertEquals(0.0, nn.fit(X, y, 7).finalLoss());
        assertEquals(7, nn.getLastReport().epochs());
    }
}
