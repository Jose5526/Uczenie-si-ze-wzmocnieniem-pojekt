from trackmaniarl.trackmania.telemetry import OpenPlanetClient, OpenPlanetClientConfig

client = OpenPlanetClient(OpenPlanetClientConfig(timeout_s=30))
print("Czekam na dane (30 s) - przejdz do gry i jedz...")
for i in range(20):
    v = client.read().values
    print(f"czas={v[3]/1000:.2f}s  predkosc={v[16]*3.6:.1f} km/h  pozycja=({v[4]:.1f}, {v[5]:.1f}, {v[6]:.1f})")
client.close()