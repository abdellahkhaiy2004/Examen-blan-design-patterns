package ma.enset.neuralnetwork.security;

import ma.enset.neuralnetwork.builder.NeuralNetworkBuilder;
import ma.enset.neuralnetwork.network.NeuralNetwork;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class SecurityAspectTest {

    private final SecurityContext security = SecurityContext.getInstance();

    @AfterEach
    void logout() {
        security.logout();
    }

    private NeuralNetwork trainedNetwork() {
        security.authenticate("scientist", "scientist123");
        NeuralNetwork nn = NeuralNetworkBuilder.create("s").inputLayer(1).outputLayer(1, "sigmoid").build();
        nn.fit(new double[][]{{1}}, new double[][]{{1}}, 1);
        security.logout();
        return nn;
    }

    @Test
    void anonymousUserCannotBuildNetwork() {
        AccessDeniedException e = assertThrows(AccessDeniedException.class,
                () -> NeuralNetworkBuilder.create("x").inputLayer(1).outputLayer(1, "sigmoid").build());
        assertTrue(e.getMessage().contains("non authentifié"));
    }

    @Test
    void anonymousUserCannotPredict() {
        NeuralNetwork nn = trainedNetwork();
        assertThrows(AccessDeniedException.class, () -> nn.predict(new double[]{1}));
    }

    @Test
    void userCanPredictButNotTrain() {
        NeuralNetwork nn = trainedNetwork();
        security.authenticate("user", "user123");
        assertEquals(1, nn.predict(new double[]{1}).length);
        assertThrows(AccessDeniedException.class, () -> nn.train(new double[][]{{1}}, new double[][]{{1}}, 1));
        assertThrows(AccessDeniedException.class, nn::reset);
    }

    @Test
    void adminHasAllRights() {
        NeuralNetwork nn = trainedNetwork();
        security.authenticate("admin", "admin123");
        nn.train(new double[][]{{1}}, new double[][]{{1}}, 1);
        nn.predict(new double[]{1});
        nn.reset();
    }

    @Test
    void wrongPasswordIsRejected() {
        assertThrows(AccessDeniedException.class, () -> security.authenticate("admin", "bad"));
        assertTrue(security.getCurrentUser().isEmpty());
    }

    @Test
    void securityContextIsASingleton() {
        assertSame(SecurityContext.getInstance(), SecurityContext.getInstance());
    }
}
