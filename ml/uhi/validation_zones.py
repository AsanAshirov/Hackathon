"""Reference zones named in the challenge brief (section 7), as OpenStreetMap objects.

`expected` is the organisers' expectation ("hot" / "cool"), fixed BEFORE any
temperature was computed, so the zones are an independent spatial check and not
a tuning target. `kind` separates polygons (area statistics) from linear water
corridors (buffered). Waterway relations are not assembled by the PBF reader, so
the three corridors are selected by the `name` tag of their river/canal ways.
"""
from __future__ import annotations

REFERENCE_ZONES = [
    # --- expected hotspots -------------------------------------------------
    dict(key="airport", name="Tashkent International Airport (apron and runways)", expected="hot",
         kind="polygon", osm_ids=["relation/12345328"],
         note="Dry airfield grass is hot too; not all of the signal is asphalt."),
    dict(key="sergeli_industrial", name="Southern (Sergeli) industrial zone", expected="hot",
         kind="polygon", osm_ids=["way/170184363"],
         note="Lies near the centre of today's Yangihayot district."),
    dict(key="metallurgical_plant", name="Tashkent Metallurgical Plant", expected="hot",
         kind="polygon", osm_ids=["way/568186898"], note="Southern edge of the study rectangle."),
    dict(key="mechanical_plant", name="Tashkent Mechanical Plant (former TAPOiCh)", expected="hot",
         kind="polygon", osm_ids=["way/84098867"], note="Large metal roofs: emissivity may bias LST low."),
    dict(key="kuylyuk_market", name="Kuylyuk (Qo'yliq) wholesale market", expected="hot",
         kind="polygon", osm_ids=["way/83270085"]),
    dict(key="sergeli_car_market", name="Sergeli car market", expected="hot",
         kind="polygon", osm_ids=["way/82790869"]),
    dict(key="abu_sahiy_market", name="Abu Sahiy / Bek Baraka wholesale cluster", expected="hot",
         kind="polygon", osm_ids=["way/138208293", "way/138208592"],
         note="At the city edge; Bek Baraka geocodes to Zangiota district of Tashkent region."),
    # --- cool benchmarks ---------------------------------------------------
    dict(key="botanical_garden", name="Botanical Garden", expected="cool",
         kind="polygon", osm_ids=["relation/2529374"], note="Main green reference."),
    dict(key="navoi_park", name="Alisher Navoi National Park", expected="cool",
         kind="polygon", osm_ids=["way/32003705"]),
    dict(key="yangi_uzbekiston_park", name="Yangi O'zbekiston Park", expected="cool",
         kind="polygon", osm_ids=["way/968053066"],
         note="Young planting and large paved plazas may not read as cool."),
    dict(key="ecopark", name="Ecopark (Babur)", expected="cool",
         kind="polygon", osm_ids=["way/1472538448"], note="Small and narrow: mixed pixels."),
    dict(key="ankhor", name="Ankhor canal corridor", expected="cool",
         kind="line", osm_ids=[], waterway_names=["Anhor"], note="Channel narrower than a thermal pixel."),
    dict(key="bozsu", name="Bozsu canal corridor", expected="cool",
         kind="line", osm_ids=[], waterway_names=["Бозсу", "Boʻzsuv"], note="Channel narrower than a thermal pixel."),
    dict(key="chirchik", name="Chirchik river corridor", expected="cool",
         kind="line", osm_ids=[], waterway_names=["Chirchiq"]),
]
