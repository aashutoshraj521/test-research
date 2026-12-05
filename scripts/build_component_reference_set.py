"""Construct COMPONENT_REFERENCE_ANNOTATIONS.csv from visually reviewed QA sheets with image-grouped calibration/held-out split."""

import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent


# Manual visual labels verified directly on outputs/instance_eval/component_qa_sheets/comp_qa_01..21.png
# Format: component_id -> (manual_label, diff_tags_comma_sep, qa_note)
MANUAL_ANNOTATIONS: Dict[str, Tuple[str, str, str]] = {
    # Sheet 1
    "ILSVRC2012_val_00000179__box_01__comp_002": ("genuine_target_part", "small_insufficient_info", "Small brown patch on sorrel horse chest"),
    "ILSVRC2012_val_00000564__box_00__comp_002": ("other_object", "similar_appearance_diff_obj,overlapping_neighbor_box", "Separate chef/steak knife inside overlapping cleaver box"),
    "ILSVRC2012_val_00001731__box_04__comp_006": ("ambiguous", "small_insufficient_info", "12px quantized/posterized artifact speck on balloon stripe"),
    "ILSVRC2012_val_00001881__box_00__comp_002": ("genuine_target_part", "diff_appearance_same_obj", "Product package inside vending machine window"),
    "ILSVRC2012_val_00002068__box_03__comp_002": ("genuine_target_part", "diff_appearance_same_obj,occluded_target", "Green plastic clasp/head of target safety pin"),
    "ILSVRC2012_val_00002271__box_00__comp_002": ("other_object", "diff_appearance_same_obj", "White cloth saddlebag/pack strapped on top of camel"),
    "ILSVRC2012_val_00002271__box_02__comp_003": ("genuine_target_part", "occluded_target,diff_appearance_same_obj", "Right camel head separated from legs by saddle"),
    "ILSVRC2012_val_00002743__box_01__comp_004": ("genuine_target_part", "occluded_target,diff_appearance_same_obj", "Spiny lobster antenna separated by thin gap"),
    "ILSVRC2012_val_00003188__box_00__comp_002": ("genuine_target_part", "small_insufficient_info", "19px edge/stylus tip fragment on hand-held computer"),
    "ILSVRC2012_val_00003219__box_00__comp_002": ("unwanted_background", "", "Blue sky rectangle captured between ship rigging cables"),
    # Sheet 2
    "ILSVRC2012_val_00003219__box_00__comp_003": ("unwanted_background", "small_insufficient_info", "15px blue sky patch between ship rigging"),
    "ILSVRC2012_val_00003224__box_00__comp_002": ("genuine_target_part", "occluded_target,overlapping_neighbor_box", "Horizontal wooden bench slat occluded behind seated person"),
    "ILSVRC2012_val_00003224__box_00__comp_009": ("genuine_target_part", "occluded_target,diff_appearance_same_obj", "Metal bench frame under person boot"),
    "ILSVRC2012_val_00004054__box_03__comp_004": ("genuine_target_part", "occluded_target", "Brass cornet tubing behind player fingers"),
    "ILSVRC2012_val_00004871__box_00__comp_005": ("genuine_target_part", "diff_appearance_same_obj,occluded_target", "Glowing green clock numeral 3 on analog clock face"),
    "ILSVRC2012_val_00004871__box_00__comp_012": ("genuine_target_part", "diff_appearance_same_obj,occluded_target", "Glowing green clock numeral 7 on analog clock face"),
    "ILSVRC2012_val_00005262__box_00__comp_006": ("ambiguous", "small_insufficient_info", "10px green speck ambiguous between leaf and vine snake"),
    "ILSVRC2012_val_00006247__box_02__comp_002": ("genuine_target_part", "overlapping_neighbor_box", "Slot machine bezel trim separated by glare"),
    "ILSVRC2012_val_00006504__box_02__comp_002": ("genuine_target_part", "", "Syringe barrel flange/edge fragment"),
    "ILSVRC2012_val_00006693__box_00__comp_002": ("genuine_target_part", "diff_appearance_same_obj", "Sailboat stay/mast line on yawl"),
    # Sheet 3
    "ILSVRC2012_val_00006693__box_06__comp_002": ("genuine_target_part", "overlapping_neighbor_box", "Base/sail corner of sailboat mast"),
    "ILSVRC2012_val_00006695__box_00__comp_004": ("genuine_target_part", "occluded_target", "Lower joint of oboe separated by musician fingers"),
    "ILSVRC2012_val_00007041__box_00__comp_002": ("genuine_target_part", "diff_appearance_same_obj,occluded_target", "Right side strap of neck brace"),
    "ILSVRC2012_val_00007041__box_00__comp_003": ("genuine_target_part", "diff_appearance_same_obj,occluded_target", "Left side strap of neck brace"),
    "ILSVRC2012_val_00007536__box_02__comp_002": ("genuine_target_part", "occluded_target", "French horn tubing separated by hand"),
    "ILSVRC2012_val_00007536__box_03__comp_002": ("genuine_target_part", "occluded_target,overlapping_neighbor_box", "French horn rim fragment near player hand"),
    "ILSVRC2012_val_00007821__box_01__comp_002": ("genuine_target_part", "occluded_target", "Front curved tip of yellow ski separated by pole"),
    "ILSVRC2012_val_00007821__box_04__comp_002": ("genuine_target_part", "occluded_target,overlapping_neighbor_box", "Front section of white/red ski behind vertical ski pole"),
    "ILSVRC2012_val_00008164__box_00__comp_007": ("unwanted_background", "", "Open blue ocean water inside coral reef box"),
    "ILSVRC2012_val_00008164__box_00__comp_017": ("unwanted_background", "", "Open blue ocean water inside coral reef box"),
    # Sheet 4
    "ILSVRC2012_val_00008164__box_00__comp_062": ("unwanted_background", "small_insufficient_info", "10px open blue water inside coral reef box"),
    "ILSVRC2012_val_00008301__box_00__comp_002": ("unwanted_background", "", "Dark wall/shadow gap beside bookcase"),
    "ILSVRC2012_val_00009232__box_00__comp_002": ("genuine_target_part", "diff_appearance_same_obj", "Scorpion tail and stinger detached at image/box boundary"),
    "ILSVRC2012_val_00009232__box_00__comp_006": ("genuine_target_part", "diff_appearance_same_obj", "Scorpion left leg tip touching image border"),
    "ILSVRC2012_val_00010009__box_00__comp_002": ("genuine_target_part", "diff_appearance_same_obj", "ATV snowplow mounting bracket/handle"),
    "ILSVRC2012_val_00011268__box_01__comp_002": ("unwanted_background", "small_insufficient_info", "12px metallic ray-gun barrel behind plunger"),
    "ILSVRC2012_val_00011268__box_03__comp_002": ("genuine_target_part", "overlapping_neighbor_box", "Rubber suction cup rim of top-right plunger"),
    "ILSVRC2012_val_00011268__box_03__comp_003": ("ambiguous", "overlapping_neighbor_box", "Borderline suction-cup collar touching steampunk mount"),
    "ILSVRC2012_val_00011288__box_00__comp_011": ("unwanted_background", "small_insufficient_info", "19px dark interior shadow inside wardrobe"),
    "ILSVRC2012_val_00011348__box_06__comp_002": ("other_object", "similar_appearance_diff_obj,overlapping_neighbor_box", "Adjacent green strawberry overlapping target green strawberry"),
    # Sheet 5
    "ILSVRC2012_val_00011877__box_00__comp_002": ("unwanted_background", "small_insufficient_info", "15px dark water shadow beneath otter belly"),
    "ILSVRC2012_val_00012171__box_01__comp_007": ("unwanted_background", "overlapping_neighbor_box", "Sofa cushion fold under basenji paw"),
    "ILSVRC2012_val_00012457__box_00__comp_002": ("genuine_target_part", "diff_appearance_same_obj", "White whisker strand on cougar cheek"),
    "ILSVRC2012_val_00012677__box_00__comp_005": ("unwanted_background", "small_insufficient_info", "13px brown plant twig next to cricket leg"),
    "ILSVRC2012_val_00013000__box_00__comp_002": ("genuine_target_part", "occluded_target", "Vacuum cleaner housing/hose section around wheel"),
    "ILSVRC2012_val_00013000__box_03__comp_003": ("genuine_target_part", "diff_appearance_same_obj,occluded_target", "Vertical vacuum wand/cord separated from lower nozzle"),
    "ILSVRC2012_val_00013576__box_03__comp_002": ("genuine_target_part", "diff_appearance_same_obj,overlapping_neighbor_box", "Blue wooden stick of target pinwheel"),
    "ILSVRC2012_val_00014079__box_00__comp_002": ("genuine_target_part", "occluded_target", "Lower curved dish segment of solar dish separated by strut"),
    "ILSVRC2012_val_00014683__box_00__comp_003": ("unwanted_background", "", "Blurred pink/green background flower petal behind walking stick"),
    "ILSVRC2012_val_00014683__box_00__comp_004": ("unwanted_background", "", "Blurred pink background flower petal behind walking stick"),
    # Sheet 6
    "ILSVRC2012_val_00014683__box_00__comp_006": ("unwanted_background", "", "Pink background flower petal behind walking stick"),
    "ILSVRC2012_val_00014683__box_00__comp_009": ("unwanted_background", "small_insufficient_info", "21px pale yellow background petal/leaf"),
    "ILSVRC2012_val_00015207__box_00__comp_003": ("genuine_target_part", "overlapping_neighbor_box", "Wooden headstock extension of electric guitar"),
    "ILSVRC2012_val_00015207__box_01__comp_004": ("genuine_target_part", "overlapping_neighbor_box", "Wooden headstock extension of electric guitar"),
    "ILSVRC2012_val_00015752__box_02__comp_002": ("genuine_target_part", "occluded_target", "Tail/body curve of eel emerging behind sand/rocks"),
    "ILSVRC2012_val_00017246__box_00__comp_008": ("unwanted_background", "", "Dark wall shadow outside prison bars"),
    "ILSVRC2012_val_00018057__box_00__comp_002": ("genuine_target_part", "diff_appearance_same_obj", "Rifle sling/strap/handguard detail on assault rifle"),
    "ILSVRC2012_val_00018057__box_00__comp_003": ("unwanted_background", "", "Soldier camouflage uniform collar patch (numeral 13)"),
    "ILSVRC2012_val_00018246__box_01__comp_002": ("unwanted_background", "overlapping_neighbor_box", "Pedestrian leg/bag overlapping taxi box"),
    "ILSVRC2012_val_00018246__box_04__comp_002": ("other_object", "similar_appearance_diff_obj,overlapping_neighbor_box", "Rear corner of neighboring yellow cab"),
    # Sheet 7
    "ILSVRC2012_val_00018514__box_00__comp_004": ("genuine_target_part", "diff_appearance_same_obj", "Wooden case rim of treadle sewing machine"),
    "ILSVRC2012_val_00018514__box_00__comp_005": ("genuine_target_part", "overlapping_neighbor_box", "Wooden handle/rim of sewing machine cover"),
    "ILSVRC2012_val_00018514__box_00__comp_010": ("unwanted_background", "", "Tablecloth/floor corner beneath sewing machine"),
    "ILSVRC2012_val_00019099__box_00__comp_012": ("unwanted_background", "", "Posterized red background artifact near howler monkey"),
    "ILSVRC2012_val_00019527__box_00__comp_002": ("genuine_target_part", "diff_appearance_same_obj,occluded_target", "Thin mantis antenna above head"),
    "ILSVRC2012_val_00019796__box_00__comp_003": ("unwanted_background", "", "Office chair armrest in front of desk"),
    "ILSVRC2012_val_00019796__box_00__comp_005": ("unwanted_background", "", "Office chair base/caster rail below desk"),
    "ILSVRC2012_val_00019796__box_00__comp_045": ("unwanted_background", "small_insufficient_info", "12px dark chair cushion shadow"),
    "ILSVRC2012_val_00019796__box_00__comp_057": ("unwanted_background", "small_insufficient_info", "10px dark chair cushion"),
    "ILSVRC2012_val_00019937__box_01__comp_003": ("other_object", "similar_appearance_diff_obj,overlapping_neighbor_box", "Hind leg/paw of neighboring Arctic fox"),
    # Sheet 8
    "ILSVRC2012_val_00020005__box_00__comp_003": ("unwanted_background", "", "Green posterized background leaf under daisy"),
    "ILSVRC2012_val_00020697__box_00__comp_002": ("unwanted_background", "", "Chain-link fence/gravel patch below passenger rail car"),
    "ILSVRC2012_val_00021099__box_00__comp_005": ("ambiguous", "", "Barber coat/arm fold where C1 itself mixes barber and chair"),
    "ILSVRC2012_val_00021099__box_00__comp_006": ("genuine_target_part", "diff_appearance_same_obj", "Dark metal footrest/base of barber chair"),
    "ILSVRC2012_val_00022166__box_00__comp_019": ("genuine_target_part", "small_insufficient_info", "11px metallic mesh patch on strainer"),
    "ILSVRC2012_val_00022511__box_02__comp_002": ("other_object", "similar_appearance_diff_obj,overlapping_neighbor_box", "Cut piece of neighboring jackfruit slice in bag"),
    "ILSVRC2012_val_00023445__box_00__comp_002": ("other_object", "similar_appearance_diff_obj,overlapping_neighbor_box", "Tail/fur tip of neighboring mongoose across cage bars"),
    "ILSVRC2012_val_00023520__box_00__comp_002": ("unwanted_background", "", "Dark rocky seafloor outside sea anemone tentacles"),
    "ILSVRC2012_val_00023839__box_01__comp_002": ("genuine_target_part", "diff_appearance_same_obj,occluded_target,overlapping_neighbor_box", "Wooden bedpost of four-poster bed separated by canopy curtain"),
    "ILSVRC2012_val_00023839__box_01__comp_014": ("genuine_target_part", "small_insufficient_info", "11px brown wood patch on four-poster bedpost"),
    # Sheet 9
    "ILSVRC2012_val_00024348__box_00__comp_010": ("unwanted_background", "", "Cabinet/mirror wall reflection behind four-poster bed"),
    "ILSVRC2012_val_00024348__box_00__comp_019": ("genuine_target_part", "small_insufficient_info", "20px wooden headboard corner of four-poster bed"),
    "ILSVRC2012_val_00024638__box_00__comp_002": ("unwanted_background", "", "Person bare arm and white sleeve next to plunger stick"),
    "ILSVRC2012_val_00024906__box_02__comp_002": ("genuine_target_part", "occluded_target,overlapping_neighbor_box", "Stern/rear half of orange canoe separated by paddle"),
    "ILSVRC2012_val_00025500__box_00__comp_002": ("genuine_target_part", "diff_appearance_same_obj,occluded_target", "Beaver front paw/claws holding wooden stick"),
    "ILSVRC2012_val_00026374__box_00__comp_003": ("genuine_target_part", "occluded_target,diff_appearance_same_obj", "Hog ear/forehead separated behind wooden fence post"),
    "ILSVRC2012_val_00026409__box_00__comp_002": ("unwanted_background", "", "Track barrier/log in foreground of moped"),
    "ILSVRC2012_val_00026409__box_00__comp_003": ("unwanted_background", "", "Background spectator/crowd behind moped"),
    "ILSVRC2012_val_00026409__box_01__comp_002": ("unwanted_background", "", "Track tape/fence behind distant moped"),
    "ILSVRC2012_val_00027199__box_00__comp_005": ("unwanted_background", "", "Person hand reaching inside cradle"),
    # Sheet 10
    "ILSVRC2012_val_00027236__box_00__comp_002": ("unwanted_background", "", "Dry grass/leaf on ground below worm fence"),
    "ILSVRC2012_val_00027236__box_00__comp_003": ("unwanted_background", "small_insufficient_info", "21px dirt/rock patch in grass field"),
    "ILSVRC2012_val_00027547__box_00__comp_002": ("genuine_target_part", "diff_appearance_same_obj,occluded_target", "Lower metal plow blade of snowplow beneath snow pile"),
    "ILSVRC2012_val_00027636__box_01__comp_005": ("unwanted_background", "", "Dark wall shadow below medicine chest"),
    "ILSVRC2012_val_00027636__box_01__comp_006": ("unwanted_background", "", "Dark shadow/towel below medicine chest"),
    "ILSVRC2012_val_00027636__box_01__comp_026": ("genuine_target_part", "small_insufficient_info", "16px interior shelf edge inside medicine chest"),
    "ILSVRC2012_val_00027636__box_01__comp_039": ("unwanted_background", "small_insufficient_info", "10px dark shadow below medicine cabinet"),
    "ILSVRC2012_val_00027816__box_02__comp_002": ("genuine_target_part", "overlapping_neighbor_box", "Wing/back feathers of right black swan"),
    "ILSVRC2012_val_00027816__box_02__comp_003": ("genuine_target_part", "overlapping_neighbor_box", "Curled tail feathers of right black swan"),
    "ILSVRC2012_val_00027995__box_04__comp_002": ("genuine_target_part", "occluded_target", "Mink fur/body separated by wire cage grid"),
    # Sheet 11
    "ILSVRC2012_val_00028714__box_00__comp_002": ("unwanted_background", "", "Rider black shorts above unicycle seat"),
    "ILSVRC2012_val_00029183__box_02__comp_007": ("unwanted_background", "", "Beige surface/handle beside paintbrush"),
    "ILSVRC2012_val_00029183__box_02__comp_014": ("unwanted_background", "small_insufficient_info", "13px beige background between brushes"),
    "ILSVRC2012_val_00029258__box_00__comp_002": ("unwanted_background", "", "Sky/cloud patch at top-left above palace"),
    "ILSVRC2012_val_00029258__box_00__comp_003": ("genuine_target_part", "overlapping_neighbor_box", "Left corner turret/dome of palace"),
    "ILSVRC2012_val_00029379__box_01__comp_003": ("genuine_target_part", "diff_appearance_same_obj", "Wooden stand/bracket on left drum"),
    "ILSVRC2012_val_00029694__box_00__comp_002": ("genuine_target_part", "", "Bottom wooden base bar of guillotine"),
    "ILSVRC2012_val_00029694__box_00__comp_003": ("genuine_target_part", "", "Left wooden base foot of guillotine"),
    "ILSVRC2012_val_00029809__box_02__comp_002": ("other_object", "similar_appearance_diff_obj", "Spindle/arm of neighboring rocking chair"),
    "ILSVRC2012_val_00029809__box_03__comp_002": ("genuine_target_part", "occluded_target,overlapping_neighbor_box", "Lower seat/legs of target rocking chair separated by overlap"),
    # Sheet 12
    "ILSVRC2012_val_00029907__box_00__comp_002": ("genuine_target_part", "diff_appearance_same_obj", "White ship mast on ocean liner"),
    "ILSVRC2012_val_00029947__box_00__comp_003": ("genuine_target_part", "diff_appearance_same_obj,occluded_target", "Mid-section of frilled lizard tail on left"),
    "ILSVRC2012_val_00029947__box_00__comp_004": ("genuine_target_part", "diff_appearance_same_obj,occluded_target", "Curved end tip of frilled lizard tail"),
    "ILSVRC2012_val_00029947__box_00__comp_006": ("unwanted_background", "small_insufficient_info", "20px blurred yellowish leaf/twig near tail"),
    "ILSVRC2012_val_00029947__box_00__comp_007": ("unwanted_background", "small_insufficient_info", "12px brownish background blur near twig"),
    "ILSVRC2012_val_00030621__box_00__comp_002": ("genuine_target_part", "occluded_target", "Flat ski section under skier right boot"),
    "ILSVRC2012_val_00030621__box_01__comp_002": ("unwanted_background", "", "Fallen skier ski boot/binding (not ski)"),
    "ILSVRC2012_val_00030621__box_01__comp_003": ("genuine_target_part", "occluded_target", "Second blue ski tip inside fallen skier ski box"),
    "ILSVRC2012_val_00030995__box_01__comp_002": ("unwanted_background", "", "Shadow of swing chain on concrete"),
    "ILSVRC2012_val_00031162__box_01__comp_002": ("genuine_target_part", "occluded_target,diff_appearance_same_obj", "Lower handle of spatula below person hand"),
    # Sheet 13
    "ILSVRC2012_val_00031272__box_03__comp_002": ("genuine_target_part", "overlapping_neighbor_box", "Fourth pipe of organ pipes inside box_03"),
    "ILSVRC2012_val_00031463__box_00__comp_004": ("genuine_target_part", "diff_appearance_same_obj,occluded_target", "Orange support cable/rope connecting balloon to basket"),
    "ILSVRC2012_val_00031463__box_00__comp_005": ("unwanted_background", "", "Background banner/pennant beside balloon basket"),
    "ILSVRC2012_val_00031463__box_00__comp_009": ("genuine_target_part", "small_insufficient_info", "21px wicker basket weave on hot air balloon"),
    "ILSVRC2012_val_00031463__box_00__comp_015": ("genuine_target_part", "small_insufficient_info", "11px orange rim on hot air balloon basket"),
    "ILSVRC2012_val_00031661__box_00__comp_002": ("unwanted_background", "overlapping_neighbor_box", "Brown mug handle/interior shadow behind upper rack"),
    "ILSVRC2012_val_00031661__box_01__comp_017": ("unwanted_background", "small_insufficient_info", "12px dark side gap/seal beside dishwasher"),
    "ILSVRC2012_val_00032897__box_00__comp_005": ("genuine_target_part", "occluded_target", "Binoculars eyepiece/strap loop near face"),
    "ILSVRC2012_val_00033291__box_01__comp_002": ("genuine_target_part", "occluded_target,overlapping_neighbor_box", "Lower silver blade tip of letter opener"),
    "ILSVRC2012_val_00033955__box_00__comp_002": ("unwanted_background", "small_insufficient_info", "23px dark shadow on floor under crib"),
    # Sheet 14
    "ILSVRC2012_val_00034594__box_02__comp_002": ("genuine_target_part", "occluded_target,overlapping_neighbor_box", "Silver bell of bottom cornet separated by musician hand"),
    "ILSVRC2012_val_00034594__box_04__comp_002": ("other_object", "similar_appearance_diff_obj,overlapping_neighbor_box", "Valves/tubing of neighboring middle cornet"),
    "ILSVRC2012_val_00034697__box_01__comp_002": ("unwanted_background", "", "Person head/face behind wheelbarrow handle"),
    "ILSVRC2012_val_00035532__box_01__comp_002": ("unwanted_background", "", "Dry brown grass clump next to tiger cat"),
    "ILSVRC2012_val_00035715__box_01__comp_002": ("genuine_target_part", "occluded_target", "Upper joint of bassoon above musician left hand"),
    "ILSVRC2012_val_00036175__box_00__comp_002": ("genuine_target_part", "", "Rubber foot cap of folding chair leg"),
    "ILSVRC2012_val_00036175__box_01__comp_004": ("genuine_target_part", "occluded_target,overlapping_neighbor_box", "Front seat rail of folding chair behind vertical table leg"),
    "ILSVRC2012_val_00036429__box_00__comp_002": ("genuine_target_part", "diff_appearance_same_obj", "Roof pantograph/insulator pole on electric locomotive"),
    "ILSVRC2012_val_00036519__box_00__comp_002": ("genuine_target_part", "diff_appearance_same_obj,occluded_target", "Curved black vacuum hose on canister vacuum"),
    "ILSVRC2012_val_00036583__box_00__comp_002": ("genuine_target_part", "occluded_target", "Upper bamboo tubes of panpipe separated by musician hand"),
    # Sheet 15
    "ILSVRC2012_val_00036626__box_03__comp_002": ("genuine_target_part", "occluded_target,small_insufficient_info", "22px oboe key segment under player fingers"),
    "ILSVRC2012_val_00036700__box_02__comp_006": ("other_object", "similar_appearance_diff_obj,overlapping_neighbor_box", "Hind paw of neighboring gray whippet overlapping box_02"),
    "ILSVRC2012_val_00038751__box_01__comp_002": ("other_object", "similar_appearance_diff_obj,overlapping_neighbor_box", "Muzzle/nose of neighboring malamute overlapping left dog box"),
    "ILSVRC2012_val_00038751__box_01__comp_003": ("other_object", "similar_appearance_diff_obj,overlapping_neighbor_box", "Ear/fur strip of neighboring malamute overlapping left dog box"),
    "ILSVRC2012_val_00039695__box_00__comp_002": ("genuine_target_part", "", "White fur tuft along left edge of Maltese dog"),
    "ILSVRC2012_val_00039695__box_00__comp_004": ("genuine_target_part", "", "White fur tuft on left cheek of Maltese dog"),
    "ILSVRC2012_val_00039695__box_00__comp_005": ("genuine_target_part", "small_insufficient_info", "22px white fur tuft on left cheek of Maltese dog"),
    "ILSVRC2012_val_00040081__box_00__comp_004": ("unwanted_background", "", "Green grass blade behind spider web"),
    "ILSVRC2012_val_00040358__box_00__comp_002": ("genuine_target_part", "occluded_target,diff_appearance_same_obj", "Tail fin of tench fish separated by fisherman hand"),
    "ILSVRC2012_val_00040861__box_00__comp_006": ("genuine_target_part", "diff_appearance_same_obj,overlapping_neighbor_box", "Dark resonator frame of marimba"),
    # Sheet 16
    "ILSVRC2012_val_00040861__box_02__comp_002": ("ambiguous", "overlapping_neighbor_box", "Paired mallet head where C1 is single mallet rather than marimba"),
    "ILSVRC2012_val_00040969__box_00__comp_004": ("genuine_target_part", "diff_appearance_same_obj", "Roadway guardrail/barrier on suspension bridge deck"),
    "ILSVRC2012_val_00040969__box_00__comp_009": ("unwanted_background", "", "Car driving on suspension bridge deck"),
    "ILSVRC2012_val_00040969__box_00__comp_012": ("unwanted_background", "", "Road lane marking/asphalt on suspension bridge"),
    "ILSVRC2012_val_00040969__box_00__comp_016": ("unwanted_background", "", "Dark asphalt shadow on suspension bridge roadway"),
    "ILSVRC2012_val_00040969__box_00__comp_023": ("unwanted_background", "small_insufficient_info", "18px blue sky square between bridge cables"),
    "ILSVRC2012_val_00041078__box_01__comp_002": ("genuine_target_part", "occluded_target", "Vertical microphone stand shaft segment"),
    "ILSVRC2012_val_00041078__box_01__comp_004": ("genuine_target_part", "occluded_target", "Lower vertical microphone stand shaft segment"),
    "ILSVRC2012_val_00041125__box_00__comp_002": ("genuine_target_part", "diff_appearance_same_obj", "Black ski/track tip on flying snowmobile"),
    "ILSVRC2012_val_00041309__box_00__comp_009": ("unwanted_background", "small_insufficient_info", "12px out-of-focus background behind spider web"),
    # Sheet 17
    "ILSVRC2012_val_00042074__box_02__comp_002": ("unwanted_background", "overlapping_neighbor_box", "Rider shorts/legs above unicycle wheel"),
    "ILSVRC2012_val_00042174__box_01__comp_003": ("genuine_target_part", "small_insufficient_info", "10px dark upper corner molding of china cabinet"),
    "ILSVRC2012_val_00042496__box_00__comp_002": ("genuine_target_part", "occluded_target", "Rear wheel/chainstay of tandem bicycle separated by rider legs"),
    "ILSVRC2012_val_00042496__box_00__comp_006": ("unwanted_background", "", "Front rider forearm on tandem handlebars"),
    "ILSVRC2012_val_00042834__box_01__comp_003": ("other_object", "similar_appearance_diff_obj,overlapping_neighbor_box", "Paw of neighboring upper red wolf overlapping box_01"),
    "ILSVRC2012_val_00042912__box_01__comp_002": ("genuine_target_part", "", "Tail tip of black Brabancon griffon"),
    "ILSVRC2012_val_00043023__box_01__comp_002": ("unwanted_background", "overlapping_neighbor_box", "Dark rock/ground shadow near warthog"),
    "ILSVRC2012_val_00043427__box_00__comp_002": ("genuine_target_part", "occluded_target", "Upper wooden limb of bow separated by archer arm"),
    "ILSVRC2012_val_00043427__box_01__comp_003": ("genuine_target_part", "occluded_target", "Lower curved limb of bow separated by archer arm"),
    "ILSVRC2012_val_00044162__box_00__comp_003": ("genuine_target_part", "occluded_target,diff_appearance_same_obj", "Left radiator valve/fins separated by sleeping orange cat"),
    # Sheet 18
    "ILSVRC2012_val_00044162__box_00__comp_006": ("unwanted_background", "small_insufficient_info", "13px cat paw resting on radiator"),
    "ILSVRC2012_val_00045032__box_02__comp_002": ("genuine_target_part", "diff_appearance_same_obj", "Right side-view mirror of blue semi-truck"),
    "ILSVRC2012_val_00045651__box_00__comp_002": ("unwanted_background", "", "Glass jar shadow/label below ruler"),
    "ILSVRC2012_val_00045651__box_04__comp_002": ("genuine_target_part", "", "Wooden edge fragment of top-right ruler"),
    "ILSVRC2012_val_00045761__box_03__comp_002": ("genuine_target_part", "", "Rear body/tail of target goldfish in box_03"),
    "ILSVRC2012_val_00045786__box_06__comp_002": ("unwanted_background", "overlapping_neighbor_box", "Kayaker shirt/water splash near canoe edge"),
    "ILSVRC2012_val_00046015__box_01__comp_002": ("genuine_target_part", "diff_appearance_same_obj,occluded_target,overlapping_neighbor_box", "Long thin lower legs of limpkin standing in grass"),
    "ILSVRC2012_val_00046307__box_01__comp_002": ("genuine_target_part", "occluded_target", "Long green tail feathers of bee eater separated by branch"),
    "ILSVRC2012_val_00046441__box_00__comp_002": ("genuine_target_part", "occluded_target", "Right section of white picket fence separated by standing person"),
    "ILSVRC2012_val_00046600__box_00__comp_005": ("genuine_target_part", "overlapping_neighbor_box", "Tan brick balcony/cornice on mosque tower"),
    # Sheet 19
    "ILSVRC2012_val_00046825__box_00__comp_002": ("unwanted_background", "small_insufficient_info", "19px reddish wall/cushion outside black affenpinscher"),
    "ILSVRC2012_val_00046898__box_02__comp_002": ("unwanted_background", "", "Wooden dock plank behind small catamaran"),
    "ILSVRC2012_val_00046898__box_03__comp_002": ("genuine_target_part", "diff_appearance_same_obj,overlapping_neighbor_box", "Rigging cable/stay on catamaran bow"),
    "ILSVRC2012_val_00046898__box_03__comp_003": ("genuine_target_part", "diff_appearance_same_obj,overlapping_neighbor_box", "Second rigging cable on catamaran bow"),
    "ILSVRC2012_val_00046898__box_03__comp_005": ("genuine_target_part", "diff_appearance_same_obj,overlapping_neighbor_box", "Vertical shroud/mast cable on catamaran"),
    "ILSVRC2012_val_00046898__box_03__comp_016": ("genuine_target_part", "overlapping_neighbor_box", "Blue hull edge/fender on catamaran"),
    "ILSVRC2012_val_00046898__box_03__comp_026": ("unwanted_background", "", "Distant white building reflection outside box"),
    "ILSVRC2012_val_00046898__box_03__comp_029": ("unwanted_background", "overlapping_neighbor_box", "Wooden dock post beside catamaran"),
    "ILSVRC2012_val_00046898__box_03__comp_048": ("unwanted_background", "small_insufficient_info", "24px green water ripple reflection"),
    "ILSVRC2012_val_00046898__box_03__comp_052": ("unwanted_background", "small_insufficient_info", "21px water/cable reflection"),
    # Sheet 20
    "ILSVRC2012_val_00047073__box_00__comp_011": ("unwanted_background", "", "Yellow overexposed background artifact near goose"),
    "ILSVRC2012_val_00047073__box_00__comp_014": ("unwanted_background", "", "Yellow overexposed background artifact near goose"),
    "ILSVRC2012_val_00047073__box_00__comp_017": ("unwanted_background", "", "Yellow overexposed background artifact near goose"),
    "ILSVRC2012_val_00047073__box_00__comp_025": ("unwanted_background", "", "Yellow overexposed background artifact near goose"),
    "ILSVRC2012_val_00047073__box_00__comp_046": ("unwanted_background", "small_insufficient_info", "11px yellow background artifact near goose"),
    "ILSVRC2012_val_00047073__box_00__comp_048": ("unwanted_background", "small_insufficient_info", "10px yellow background artifact near goose"),
    "ILSVRC2012_val_00047074__box_00__comp_003": ("genuine_target_part", "occluded_target", "Left wooden bedpost segment behind bedside lamp"),
    "ILSVRC2012_val_00047074__box_00__comp_004": ("unwanted_background", "", "Bedside lampshade base next to four-poster bed"),
    "ILSVRC2012_val_00047479__box_02__comp_003": ("genuine_target_part", "occluded_target", "Dark fur/paw patch of left affenpinscher behind plant leaves"),
    "ILSVRC2012_val_00047479__box_02__comp_004": ("genuine_target_part", "occluded_target", "Dark fur/paw patch of left affenpinscher behind plant leaves"),
    # Sheet 21
    "ILSVRC2012_val_00047500__box_00__comp_002": ("unwanted_background", "", "White background wall patch to right of hare ears"),
    "ILSVRC2012_val_00047871__box_01__comp_004": ("unwanted_background", "small_insufficient_info", "17px coral/rock patch beneath sea cucumber"),
    "ILSVRC2012_val_00048272__box_00__comp_005": ("unwanted_background", "overlapping_neighbor_box", "Brown wall/floor patch outside top-right of mousetrap box"),
    "ILSVRC2012_val_00048272__box_01__comp_003": ("genuine_target_part", "occluded_target,overlapping_neighbor_box", "Left white metal spring/base bar of mousetrap separated by mouse"),
    "ILSVRC2012_val_00048272__box_01__comp_004": ("unwanted_background", "", "Mouse front paw/nose resting on mousetrap"),
    "ILSVRC2012_val_00048272__box_01__comp_009": ("unwanted_background", "", "Mouse fur/claw resting on mousetrap"),
    "ILSVRC2012_val_00048272__box_01__comp_010": ("unwanted_background", "", "Mouse mouth/fur on mousetrap"),
    "ILSVRC2012_val_00049142__box_01__comp_003": ("genuine_target_part", "diff_appearance_same_obj,small_insufficient_info", "21px orange flame tip on juggling torch"),
    "ILSVRC2012_val_00049216__box_00__comp_002": ("genuine_target_part", "diff_appearance_same_obj", "Dark dorsal fin edge of anemone fish separated by white stripe"),
}


def main():
    base_dir = ROOT_DIR / "outputs" / "instance_eval"
    cand_df = pd.read_csv(base_dir / "COMPONENT_QA_CANDIDATES.csv")
    assert len(cand_df) == len(MANUAL_ANNOTATIONS), f"Count mismatch: {len(cand_df)} vs {len(MANUAL_ANNOTATIONS)}"
    assert set(cand_df["component_id"]) == set(MANUAL_ANNOTATIONS.keys()), "Component ID keys mismatch!"

    cand_df["manual_label"] = cand_df["component_id"].map(lambda k: MANUAL_ANNOTATIONS[k][0])
    cand_df["difficult_tags"] = cand_df["component_id"].map(lambda k: MANUAL_ANNOTATIONS[k][1])
    cand_df["qa_note"] = cand_df["component_id"].map(lambda k: MANUAL_ANNOTATIONS[k][2])
    cand_df["is_genuine_target_part"] = np.where(
        cand_df["manual_label"] == "genuine_target_part",
        1.0,
        np.where(cand_df["manual_label"].isin(["unwanted_background", "other_object"]), 0.0, np.nan),
    )

    for tag in [
        "diff_appearance_same_obj",
        "similar_appearance_diff_obj",
        "occluded_target",
        "small_insufficient_info",
        "overlapping_neighbor_box",
    ]:
        cand_df[f"case_{tag}"] = cand_df["difficult_tags"].str.contains(tag, na=False).astype(int)

    # Image-grouped stratified 50/50 split into calibration vs held_out_eval
    # Keeps EVERY component originating from the same source image in the same split
    rng = np.random.default_rng(42)
    img_summary = (
        cand_df.groupby("image_id", sort=True)
        .agg(
            has_other=("manual_label", lambda s: int((s == "other_object").any())),
            has_fg=("manual_label", lambda s: int((s == "genuine_target_part").any())),
            has_t1=("is_tier1_verified", "max"),
            n_comps=("component_id", "count"),
        )
        .reset_index()
    )
    img_summary["stratum_key"] = (
        img_summary["has_other"].astype(str)
        + "_"
        + img_summary["has_fg"].astype(str)
        + "_"
        + img_summary["has_t1"].astype(str)
    )
    img_to_split = {}
    for _, sgrp in img_summary.groupby("stratum_key", sort=True):
        imgs = sgrp["image_id"].tolist()
        rng.shuffle(imgs)
        # Alternate assignment sorted by n_comps slightly or random after shuffle
        for idx_i, im in enumerate(imgs):
            img_to_split[im] = "calibration" if (idx_i % 2 == 0) else "held_out_eval"

    cand_df["eval_split"] = cand_df["image_id"].map(img_to_split)

    # Verify zero image overlap across splits
    cal_imgs = set(cand_df.loc[cand_df["eval_split"] == "calibration", "image_id"])
    ev_imgs = set(cand_df.loc[cand_df["eval_split"] == "held_out_eval", "image_id"])
    assert len(cal_imgs & ev_imgs) == 0, "Image leakage detected across calibration and held_out_eval!"

    out_cols = [
        "component_id", "instance_id", "image_id", "box_idx", "wnid", "class_name",
        "eval_split", "is_tier1_verified", "comp_rank", "num_components_in_instance",
        "component_area_px", "ref_area_px", "relative_component_area",
        "distance_from_ref_px", "centroid_distance_from_ref_px", "normalized_distance_to_ref",
        "within_2px_of_ref", "within_3px_of_ref",
        "overlap_with_target_box_px", "overlap_with_target_box_ratio",
        "overlap_with_neighbor_box_px", "overlap_with_neighbor_box_ratio",
        "exclusive_neighbor_box_overlap_px", "touches_image_boundary",
        "manual_label", "is_genuine_target_part", "difficult_tags",
        "case_diff_appearance_same_obj", "case_similar_appearance_diff_obj",
        "case_occluded_target", "case_small_insufficient_info", "case_overlapping_neighbor_box",
        "qa_note",
    ]
    out_df = cand_df[out_cols].copy()
    out_df.to_csv(ROOT_DIR / "COMPONENT_REFERENCE_ANNOTATIONS.csv", index=False)

    print("Saved COMPONENT_REFERENCE_ANNOTATIONS.csv:", len(out_df), "components across", out_df["image_id"].nunique(), "images")
    print("Label counts:", out_df["manual_label"].value_counts().to_dict())
    print("Split counts:")
    for sp, grp in out_df.groupby("eval_split"):
        print(f"  {sp}: {len(grp)} comps, {grp['image_id'].nunique()} imgs | labels={grp['manual_label'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
