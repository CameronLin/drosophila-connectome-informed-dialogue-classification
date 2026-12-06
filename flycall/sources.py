"""固定版本的外部檔案:MaleCNS v1.0(CC BY 4.0)。詳見 SOURCES.md。"""

BASE_URL = "https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome/"

WEIGHTS = {
    "name": "connectome-weights-male-cns-v1.0-minconf-0.5.feather",
    "generation": "1780494887545976",
    "bytes": 1_051_241_946,
    "sha256": "e35da783d1c686b2b58b3b87cd6a403ae43bfcfba8bff28e08ef752c1a56afc1",
}
NEUROTRANSMITTERS = {
    "name": "body-neurotransmitters-male-cns-v1.0.feather",
    "generation": "1780894899156750",
    "bytes": 43_282_834,
    "sha256": "95c9289220663abeb3409f3ad9e5a7f8a53f8093f5139d15502cd08da8879621",
}
CONNECTOME_FILES = (WEIGHTS, NEUROTRANSMITTERS)
