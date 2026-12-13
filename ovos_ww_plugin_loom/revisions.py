"""Pinned revisions of the loom exports in the Hugging Face org OpenVoiceOS-Model-Exports.

Each table maps a model name to the commit of its repo `<family>-<slug>-loom`,
where the slug is the lower-case name with `_` and `.` replaced by `-`.
"""

ORG = "OpenVoiceOS-Model-Exports"

# Precise: name -> revision
PRECISE = {
    "android": "6848c1b97bbf065c04e1005053a2fca42cb2223b",
    "athena-en-0.3.0-20190801-eltocino": "56a007ef8fa0af9681f1d8e8679169c230e871c7",
    "christopher": "42ef305c05956f27a2906c4c8e776bcbf97f604e",
    "computer": "d378160767190f91868b010cde5f10b185ae174a",
    "cough_cv": "f4c26df629bfb7c7b355608a20a8f6f951c2182c",
    "eyordenador-es-0.2.0-20190815-eltocino": "eb88dfffd75a9a3b89b8970b1237bb6bcb4ac369",
    "eyordenador-es-0.3.0-20190815-eltocino": "98bb7cf64b3ed6ea4b91aa5318704f0cbb6a60eb",
    "hey_chatterbox": "f4352ee25a90f25e310250b692c2c98706e5a29d",
    "hey_firefox": "1e70d7c8acca1fbc19140a49e39d1c2f64b33ce6",
    "hey_k9": "e12b618bd35ae0849b8f736583292646a1737a28",
    "hey_kit": "9df3f04d709aeb86b69a868a5a3401885c0f8643",
    "hey_moxie": "8e0c07ff187ec7fb60f46a22efcce4ce929d6f2a",
    "hey_mycroft": "e7012006bc5f35fdc75aafca94b7f93da744ef50",
    "hey_mycroft_mk1": "fce85b5c0af60aae19e91daf78f8230b22129ae9",
    "hey_robin": "735bf354eeab519c70b06224b21fb75eb653f3f3",
    "hey_scout": "15389afbb2a40a462f865f84973617111ab632ca",
    "jarvis": "567cf0a74e32fbaa4786d3f8210786e61e27bcf3",
    "marvin": "7916e5fc85552542d4f2b323d925804db28cbfdd",
    "o_sauro": "1318eca81c8e7eaec8ad2e197211ededd89f7563",
    "sheila": "0f640418b0247c55a217035552fc646481e3875f",
}

# openWakeWord: name -> revision
OPENWAKEWORD = {
    "alexa": "1d5aec5fe8eab03da546cf25dcec1b209d614342",
    "hey_jarvis": "b4195aa05470504c81d11243e30a003a7c1128cb",
    "hey_mycroft": "18b75f0109554a9195df9a47acb91234e259081d",
    "hey_rhasspy": "15ed4941f0ea2ee34237c38e82fc55ff4f272362",
    "timer": "f70ddd809d6f932ce8d108e4f3751c376d4795bd",
    "weather": "c41caef45fa839bf23916e4e3aaa94ce886a7362",
}

# microWakeWord: name -> (revision, ms per model step, probability cutoff, sliding window in steps).
# The v2 models take 3 feature frames of 10 ms per step; the v1 models take 1 frame of 20 ms.
# The vad model is a voice activity detector, not a wake word, so it has no row.
MICROWAKEWORD = {
    "alexa": ("859f159ac674df9d4c2128479f152c521e5a3a1b", 30, 0.9, 5),
    "alexa_v1": ("eae0aa938e6bd0aeb36f32fdba4b82c02ffa53f5", 20, 0.66, 10),
    "choo_choo_homie": ("1426b76a86b4516510a1c23f303884b065cfb409", 30, 0.97, 5),
    "hey_home_assistant": ("4fc3c57c9d859e05e0366d10db31864736a54ee2", 30, 0.97, 5),
    "hey_jarvis": ("9abc2f4d2980011c6b2a910c86bfcc2e494a2255", 30, 0.97, 5),
    "hey_jarvis_v1": ("64f09440a65bf4bd30409c8e97310277074915f3", 20, 0.5, 10),
    "hey_mycroft": ("0fd65841158baaa08eb6a1bd3ddcdf8ae55f5d44", 30, 0.95, 5),
    "hey_peppa_pig": ("562707e80d269bc77849e5acb8073a17a01c610d", 30, 0.97, 5),
    "okay_computer": ("36e7412c7f857ce7c8814af037618ce0e52d7edc", 30, 0.97, 5),
    "okay_nabu": ("30dd49c43e6c50bf736568bd8b43696e02ab5c25", 30, 0.97, 5),
    "okay_nabu_v1": ("9a6135c2dec5b7d3dc2fad3d9dd1e96569c45eb8", 20, 0.5, 10),
}
