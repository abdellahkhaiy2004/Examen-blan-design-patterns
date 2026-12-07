package ma.enset.neuralnetwork;

import ma.enset.neuralnetwork.activation.ActivationFunctionFactory;
import ma.enset.neuralnetwork.activation.legacy.LegacyActivationAdapter;
import ma.enset.neuralnetwork.activation.legacy.LegacyTanhFunction;
import ma.enset.neuralnetwork.aspects.LoggingAspect;
import ma.enset.neuralnetwork.builder.NeuralNetworkBuilder;
import ma.enset.neuralnetwork.init.RandomWeightInitializer;
import ma.enset.neuralnetwork.layer.decorator.StatisticsLayerDecorator;
import ma.enset.neuralnetwork.layer.decorator.TimingLayerDecorator;
import ma.enset.neuralnetwork.network.NeuralNetwork;
import ma.enset.neuralnetwork.observer.Dashboard;
import ma.enset.neuralnetwork.security.AccessDeniedException;
import ma.enset.neuralnetwork.security.SecurityContext;
import ma.enset.neuralnetwork.training.BackPropagationTrainer;
import ma.enset.neuralnetwork.training.TrainingReport;
import ma.enset.neuralnetwork.visitor.SummaryVisitor;

import java.io.File;
import java.util.Arrays;
import java.util.logging.Level;

/**
 * Démonstration : réseau 3-5-2 de la figure 11.1. Il apprend à classer un vecteur
 * de 3 valeurs dans [0, 1] selon que sa moyenne est élevée (classe HIGH) ou basse (classe LOW).
 */
public class Main {

    public static void main(String[] args) throws Exception {
        new File("logs").mkdirs();
        LoggingAspect.setConsoleLevel(Level.WARNING);
        LoggingAspect.enableFileLogging("logs/neural-network.log", Level.FINE);
        SecurityContext security = SecurityContext.getInstance();

        title("1. Sécurité : construction sans être authentifié");
        try {
            NeuralNetworkBuilder.create("anonyme").inputLayer(3).outputLayer(2, "softmax").build();
        } catch (AccessDeniedException e) {
            System.out.println("Refusé : " + e.getMessage());
        }

        title("2. Builder + Factory : réseau 3-5-2 de la figure 11.1");
        security.authenticate("scientist", "scientist123");
        Dashboard dashboard = new Dashboard(System.out, 250);
        NeuralNetwork network = NeuralNetworkBuilder.create("figure-11.1")
                .inputLayer(3)
                .hiddenLayer(5, "sigmoid")
                .outputLayer(2, "softmax")
                .weightInitializer(new RandomWeightInitializer(7))
                .trainingStrategy(new BackPropagationTrainer(0.1))
                .observer(dashboard)
                .build();
        SummaryVisitor summary = new SummaryVisitor();
        network.accept(summary);
        System.out.println(summary.getReport());

        title("3. Decorator : Statistics et Timing rattachés dynamiquement à la couche cachée");
        network.decorateLayer(1, StatisticsLayerDecorator::new);
        TimingLayerDecorator timing = (TimingLayerDecorator) network.decorateLayer(1, TimingLayerDecorator::new);
        System.out.println(network.getLayer(1).describe());

        title("4. State : predict() en état CONSTRUCTION");
        try {
            network.predict(new double[]{0.1, 0.2, 0.3});
        } catch (IllegalStateException e) {
            System.out.println("Refusé : " + e.getMessage());
        }

        title("5. State + Observer : fit() fait passer CONSTRUCTION -> TRAINING -> TRAINED");
        double[][] inputs = dataset();
        double[][] targets = labels(inputs);
        TrainingReport report = network.fit(inputs, targets, 1000);
        System.out.println("Entraînement : " + report);
        System.out.printf("Précision sur les données d'entraînement : %.1f %%%n", 100 * accuracy(network, inputs, targets));

        title("6. Prédictions (probabilités HIGH, LOW)");
        double[][] samples = {{0.9, 0.8, 0.95}, {0.1, 0.05, 0.2}, {0.7, 0.6, 0.9}, {0.2, 0.3, 0.1}};
        for (double[] x : samples) {
            double[] y = network.predict(x);
            System.out.printf("%s -> [%.3f, %.3f] => %s%n", Arrays.toString(x), y[0], y[1], y[0] > y[1] ? "HIGH" : "LOW");
        }
        StatisticsLayerDecorator stats = (StatisticsLayerDecorator) timing.getWrapped();
        System.out.printf("Couche cachée : %d propagations, %.1f µs en moyenne, sorties min %.3f / moy %.3f / max %.3f%n",
                timing.getCalls(), timing.getAverageMicros(), stats.getMin(), stats.getMean(), stats.getMax());

        title("7. Strategy + Adapter : couche cachée avec l'ancienne fonction tanh adaptée");
        LegacyActivationAdapter legacy = new LegacyActivationAdapter(new LegacyTanhFunction());
        network.setActivationFunction(1, legacy);
        System.out.println(network.getLayer(1).describe());
        System.out.println("Nouvel entraînement : " + network.train(inputs, targets, 1000));
        System.out.printf("Précision sur les données d'entraînement : %.1f %%%n", 100 * accuracy(network, inputs, targets));
        System.out.println("Factory : " + ActivationFunctionFactory.create("legacy-tanh").name());

        title("8. Sécurité : un USER peut prédire mais pas entraîner");
        security.logout();
        security.authenticate("user", "user123");
        double[] p = network.predict(samples[1]);
        System.out.printf("predict autorisé : %s -> [%.3f, %.3f]%n", Arrays.toString(samples[1]), p[0], p[1]);
        try {
            network.train(inputs, targets, 10);
        } catch (AccessDeniedException e) {
            System.out.println("Refusé : " + e.getMessage());
        }
        security.logout();

        title("9. Bilan du tableau de bord");
        System.out.println(dashboard.summary());
        System.out.println("Journal de toutes les méthodes : logs/neural-network.log. Extrait (entraînement) :");
        try (var lines = java.nio.file.Files.lines(java.nio.file.Path.of("logs/neural-network.log"))) {
            lines.filter(l -> l.contains("NeuralNetwork.fit") || l.contains("NeuralNetwork.train")
                            || l.contains("checkAccess") || l.contains("authenticate"))
                    .limit(10).forEach(System.out::println);
        }
    }

    private static double accuracy(NeuralNetwork network, double[][] inputs, double[][] targets) {
        int correct = 0;
        for (int i = 0; i < inputs.length; i++) {
            double[] y = network.predict(inputs[i]);
            if ((y[0] > y[1]) == (targets[i][0] == 1)) {
                correct++;
            }
        }
        return (double) correct / inputs.length;
    }

    /** 40 vecteurs pseudo-aléatoires de 3 valeurs dans [0, 1]. */
    private static double[][] dataset() {
        java.util.Random random = new java.util.Random(2026);
        double[][] data = new double[40][3];
        for (double[] row : data) {
            for (int j = 0; j < 3; j++) {
                row[j] = random.nextDouble();
            }
        }
        return data;
    }

    /** HIGH = [1, 0] si la moyenne dépasse 0.5, LOW = [0, 1] sinon. */
    private static double[][] labels(double[][] inputs) {
        double[][] targets = new double[inputs.length][];
        for (int i = 0; i < inputs.length; i++) {
            double mean = Arrays.stream(inputs[i]).average().orElse(0);
            targets[i] = mean > 0.5 ? new double[]{1, 0} : new double[]{0, 1};
        }
        return targets;
    }

    private static void title(String text) {
        System.out.println();
        System.out.println("=== " + text + " ===");
    }
}
