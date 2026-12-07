package ma.enset.neuralnetwork.observer;

import ma.enset.neuralnetwork.network.NeuralNetwork;
import ma.enset.neuralnetwork.visitor.SummaryVisitor;

import java.io.PrintStream;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/** Tableau de bord affichant des statistiques sur l'état du réseau. */
public class Dashboard implements NetworkObserver {

    private final PrintStream out;
    private final int printEvery;
    private final List<String> transitions = new ArrayList<>();
    private int epochs;
    private double lastLoss = Double.NaN;
    private double bestLoss = Double.POSITIVE_INFINITY;

    public Dashboard() {
        this(System.out, 500);
    }

    public Dashboard(PrintStream out, int printEvery) {
        this.out = out;
        this.printEvery = printEvery;
    }

    @Override
    public void update(NetworkEvent event) {
        switch (event.type()) {
            case STATE_CHANGED -> onStateChanged(event);
            case EPOCH_COMPLETED -> onEpoch(event);
        }
    }

    private void onStateChanged(NetworkEvent event) {
        String transition = event.oldState() + " -> " + event.newState();
        transitions.add(transition);
        NeuralNetwork nn = event.source();
        SummaryVisitor summary = new SummaryVisitor();
        nn.accept(summary);
        out.printf("[Dashboard] %s | état : %s | %d couches, %d neurones, %d connexions%s%n",
                event.time().toLocalTime().withNano(0), transition, summary.getLayers(),
                summary.getNeurons(), summary.getConnections(),
                Double.isNaN(lastLoss) ? "" : String.format(" | dernière erreur %.5f", lastLoss));
    }

    private void onEpoch(NetworkEvent event) {
        epochs++;
        lastLoss = event.loss();
        bestLoss = Math.min(bestLoss, lastLoss);
        if (printEvery > 0 && event.epoch() % printEvery == 0) {
            out.printf("[Dashboard] époque %5d | erreur MSE %.5f%n", event.epoch(), event.loss());
        }
    }

    public List<String> getTransitions() {
        return Collections.unmodifiableList(transitions);
    }

    public int getEpochs() {
        return epochs;
    }

    public double getLastLoss() {
        return lastLoss;
    }

    public double getBestLoss() {
        return bestLoss;
    }

    public String summary() {
        return String.format("Transitions %s, %d époques observées, meilleure erreur %.5f",
                transitions, epochs, bestLoss);
    }
}
