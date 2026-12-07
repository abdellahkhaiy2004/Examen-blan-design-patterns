package ma.enset.neuralnetwork;

import ma.enset.neuralnetwork.security.SecurityContext;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;

/** Les tests s'exécutent avec un utilisateur DATA_SCIENTIST connecté. */
public abstract class SecuredTestSupport {

    @BeforeEach
    void login() {
        SecurityContext.getInstance().authenticate("scientist", "scientist123");
    }

    @AfterEach
    void logout() {
        SecurityContext.getInstance().logout();
    }
}
