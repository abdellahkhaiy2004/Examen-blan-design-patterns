package ma.enset.neuralnetwork.security;

import java.util.Set;

public record User(String username, String passwordHash, Set<Role> roles) {

    public boolean hasAnyRole(Role... required) {
        if (roles.contains(Role.ADMIN)) {
            return true;
        }
        for (Role r : required) {
            if (roles.contains(r)) {
                return true;
            }
        }
        return false;
    }
}
