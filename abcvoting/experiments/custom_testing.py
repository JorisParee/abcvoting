

from abcvoting.experiments.calculate_lindahl import compute_lindahl_equilibrium
from abcvoting.experiments.creation import genProfile
from abcvoting.preferences import Profile


profile: Profile = genProfile(40, 10, 0)

k = 5

lindahl = compute_lindahl_equilibrium(profile, k)

print(lindahl)