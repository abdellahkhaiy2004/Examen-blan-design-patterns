package ma.enset.neuralnetwork.security;

import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.Arrays;
import java.util.HexFormat;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Singleton : contexte de sécurité unique de l'application (utilisateurs et session courante).
 * Les mots de passe sont stockés sous forme de hash SHA-256.
 */
public final class SecurityContext {

    private static final SecurityContext INSTANCE = new SecurityContext();

    private final Map<String, User> users = new ConcurrentHashMap<>();
    private final ThreadLocal<User> currentUser = new ThreadLocal<>();

    private SecurityContext() {
        register("admin", "admin123", Role.ADMIN);
        register("scientist", "scientist123", Role.DATA_SCIENTIST, Role.USER);
        register("user", "user123", Role.USER);
    }

    public static SecurityContext getInstance() {
        return INSTANCE;
    }

    @SensitiveData
    public void register(String username, String password, Role... roles) {
        users.put(username, new User(username, hash(password), Set.copyOf(Arrays.asList(roles))));
    }

    @SensitiveData
    public User authenticate(String username, String password) {
        User user = users.get(username);
        if (user == null || !user.passwordHash().equals(hash(password))) {
            throw new AccessDeniedException("Identifiants invalides pour '" + username + "'");
        }
        currentUser.set(user);
        return user;
    }

    public void logout() {
        currentUser.remove();
    }

    public Optional<User> getCurrentUser() {
        return Optional.ofNullable(currentUser.get());
    }

    /** Vérifie que l'utilisateur courant possède l'un des rôles requis. */
    public void checkAccess(Role[] required, String operation) {
        User user = currentUser.get();
        if (user == null) {
            throw new AccessDeniedException("Accès refusé à " + operation + " : utilisateur non authentifié");
        }
        if (!user.hasAnyRole(required)) {
            throw new AccessDeniedException("Accès refusé à " + operation + " pour '" + user.username()
                    + "' : rôle requis " + Arrays.toString(required));
        }
    }

    @SensitiveData
    private static String hash(String password) {
        try {
            MessageDigest digest = MessageDigest.getInstance("SHA-256");
            return HexFormat.of().formatHex(digest.digest(password.getBytes(StandardCharsets.UTF_8)));
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException(e);
        }
    }
}
