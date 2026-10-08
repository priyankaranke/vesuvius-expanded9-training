"""The exact ordered-layer convention of the pinned original S1 trainer."""
REFERENCE='priyankaranke/vesuvius-reproduction@bb3c9f71e1f47178174eb885398b7db7823c7bec:src/train.py'
SOURCE_BLOB='03aa72b0d91b5c346db335c1bd72ea7cf43f0461'
REVERSE_SCANNED_FRAGMENTS=(
    '20230701020044','20230901184804','20230901234823','20230531193658',
    '20231007101615','20231005123333','20231011144857','20230522215721',
    '20230919113918','20230625171244','20231022170900','20231012173610',
    '20231016151000')
KNOWN_SOURCE_SEGMENTS=frozenset((
    '20230522215721','20230531193658','20230702185753','20230820203112',
    '20230826170124','20230902141231','20230903193206','20230929220926',
    '20231005123336','20231007101615','20231012184423','20231016151000',
    '20231022170901','20231031143850','20231106155351','20231210121321',
    '20231221180251','20240218140920','20240221073650','20240222111510',
    '20240223130140'))


def model_planes(segment):
    if segment not in KNOWN_SOURCE_SEGMENTS:
        raise ValueError('New source needs a verified layer mapping to the original S1 recipe: '+segment)
    planes=list(range(24,40))
    return planes[::-1] if any(tag in segment for tag in REVERSE_SCANNED_FRAGMENTS) else planes


def validate_record(row):
    if row['planes_in_model_order']!=model_planes(row['segment']):
        raise ValueError('Cached depth order differs from original S1/UNETR recipe: '+row['segment'])
