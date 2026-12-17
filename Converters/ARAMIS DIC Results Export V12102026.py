"""
ARAMIS full-field export

Introduction (PLEASE READ BEFORE RUNNING)

This code runs inside ZEISS ARAMIS (Script Editor), with the cyclic test project open. It
writes, for every stage of the project, one CSV file with every point of the surface component
COMPONENT_NAME: its reference and current position, its displacement, the strain tensor of
ARAMIS and whether the point and its strain are valid in that stage. The first stage of the
project is the reference.

What it writes, in OUTPUT_FOLDER/Full_Export (or Verification_Export, with only the first three
stages, when EXPORT_ALL is False):
    Camera1_Image_<image number>.csv    one per stage, one row per point
    Camera1_Export_Log.csv              number of valid points of every stage

The image number is the number at the end of the stage name. The point index is the position
of the point in the component, the same in every stage. ARAMIS gives the strain as a stretch
tensor (ex, ey: stretches; exy: tensor shear; e1, e2: principal stretches). They are written as
they are (ex_raw ... e2_raw), and as technical strain (stretch - 1, also in percent). Values
ARAMIS does not have for a point are left empty, with Coordinate_Valid or Strain_Valid = 0.

These files are read by "ARAMIS To EikoTwin Format V12102026.py", which rewrites them in the
format of the DIC Shakedown Analysis codes.

-Rodrigo Manzano, 12/12/2026
"""

import gom
import os
import csv
import math


"surface component to export, output folder, and all stages (True) or only the first three (False)"
COMPONENT_NAME = "Camera1"
OUTPUT_FOLDER = r"C:\Users\Administrator\Desktop\Camera1_Unit_cell\Cycling\ARAMOS_EXPORT"
EXPORT_ALL = True


"x, y, z of a point, or None if ARAMIS has no finite value for it"
def read_coordinates(point):
    try:
        values = (float(point.x), float(point.y), float(point.z))
        if all(math.isfinite(value) for value in values):
            return values
    except (AttributeError, TypeError, ValueError):
        pass
    return None


"ex, ey, exy, e1, e2 of a point, or None if ARAMIS has no finite value for it"
def read_strains(strain):
    try:
        values = (float(strain.ex), float(strain.ey), float(strain.exy),
                  float(strain.e1), float(strain.e2))
        if all(math.isfinite(value) for value in values):
            return values
    except (AttributeError, TypeError, ValueError):
        pass
    return None


"stages and surface component of the open project"
stages = gom.app.project.stages
component = gom.app.project.actual_elements[COMPONENT_NAME]

if EXPORT_ALL:
    output_folder = os.path.join(OUTPUT_FOLDER, "Full_Export")
    number_of_stages = len(stages)
else:
    output_folder = os.path.join(OUTPUT_FOLDER, "Verification_Export")
    number_of_stages = min(3, len(stages))
os.makedirs(output_folder, exist_ok=True)

print("=" * 60)
print("CAMERA 1 - FULL FIELD DIC EXPORT")
print("=" * 60)
print("Component:", COMPONENT_NAME)
print("Total project stages:", len(stages))
print("First stage:", stages[0].name)
print("Last stage:", stages[-1].name)
print("Reference stage:", stages[0].name)
print("Output folder:", output_folder)

"reference position of every point, from the first stage"
gom.script.sys.show_stage(stage=stages[0])
reference_coordinates = [read_coordinates(point) for point in component.coordinate]
number_of_points = len(reference_coordinates)
valid_reference_points = sum(point is not None for point in reference_coordinates)

print("Reference ROI entries:", number_of_points)
print("Valid reference points:", valid_reference_points)
print("Stages selected for export:", number_of_stages)
print("=" * 60)

"columns of every image file"
headers = ["Image_Number", "Point_Index",
           "X_ref_mm", "Y_ref_mm", "Z_ref_mm",
           "X_current_mm", "Y_current_mm", "Z_current_mm",
           "U_mm", "V_mm", "W_mm", "Displacement_mm",
           "ex_raw", "ey_raw", "exy_raw", "e1_raw", "e2_raw",
           "Strain_X", "Strain_Y", "Major_Strain", "Minor_Strain",
           "Strain_X_percent", "Strain_Y_percent", "Major_Strain_percent", "Minor_Strain_percent",
           "Coordinate_Valid", "Strain_Valid"]

"the log has one row per stage, written as the export goes"
log_path = os.path.join(output_folder, "Camera1_Export_Log.csv")
with open(log_path, "w", newline="") as log_file:
    log_writer = csv.writer(log_file)
    log_writer.writerow(["Stage_Index", "Image_Number", "Total_ROI_Entries", "Valid_Coordinates",
                         "Valid_Strains", "Coordinate_Validity_percent", "Strain_Validity_percent"])

    for stage_index in range(number_of_stages):
        stage = stages[stage_index]
        gom.script.sys.show_stage(stage=stage)
        "the image number is the number at the end of the stage name"
        image_number = int(stage.name.split("-")[-1])
        coordinates = list(component.coordinate)
        strains = list(component.strain)

        "every stage must have the same points as the reference"
        if len(coordinates) != number_of_points:
            raise RuntimeError("Coordinate array length mismatch at " + stage.name)
        if len(strains) != number_of_points:
            raise RuntimeError("Strain array length mismatch at " + stage.name)

        filename = "Camera1_Image_{:06d}.csv".format(image_number)
        file_path = os.path.join(output_folder, filename)
        valid_coordinates = 0
        valid_strains = 0

        "one row per point of the component"
        with open(file_path, "w", newline="") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(headers)
            for point_index in range(number_of_points):
                ref = reference_coordinates[point_index]
                current = read_coordinates(coordinates[point_index])
                strain = read_strains(strains[point_index])

                "reference and current position (empty when not valid)"
                if ref is not None:
                    x_ref, y_ref, z_ref = ref
                else:
                    x_ref, y_ref, z_ref = "", "", ""
                if current is not None:
                    x, y, z = current
                else:
                    x, y, z = "", "", ""

                "displacement, only when both positions are valid"
                if ref is not None and current is not None:
                    u = x - x_ref
                    v = y - y_ref
                    w = z - z_ref
                    displacement = math.sqrt(u * u + v * v + w * w)
                    coordinate_valid = 1
                    valid_coordinates += 1
                else:
                    u, v, w, displacement = "", "", "", ""
                    coordinate_valid = 0

                "strain: stretches as ARAMIS gives them, and technical strain (stretch - 1)"
                if strain is not None:
                    ex_raw, ey_raw, exy_raw, e1_raw, e2_raw = strain
                    ex = ex_raw - 1.0
                    ey = ey_raw - 1.0
                    major = e1_raw - 1.0
                    minor = e2_raw - 1.0
                    ex_percent = ex * 100.0
                    ey_percent = ey * 100.0
                    major_percent = major * 100.0
                    minor_percent = minor * 100.0
                    strain_valid = 1
                    valid_strains += 1
                else:
                    ex_raw, ey_raw, exy_raw, e1_raw, e2_raw = "", "", "", "", ""
                    ex, ey, major, minor = "", "", "", ""
                    ex_percent, ey_percent, major_percent, minor_percent = "", "", "", ""
                    strain_valid = 0

                writer.writerow([image_number, point_index,
                                 x_ref, y_ref, z_ref,
                                 x, y, z,
                                 u, v, w, displacement,
                                 ex_raw, ey_raw, exy_raw, e1_raw, e2_raw,
                                 ex, ey, major, minor,
                                 ex_percent, ey_percent, major_percent, minor_percent,
                                 coordinate_valid, strain_valid])

        "share of valid points in this stage, written to the log"
        coordinate_validity = 100.0 * valid_coordinates / number_of_points
        strain_validity = 100.0 * valid_strains / number_of_points
        log_writer.writerow([stage_index, image_number, number_of_points, valid_coordinates,
                             valid_strains, coordinate_validity, strain_validity])
        log_file.flush()

        print("[{}/{}] Exported: {}".format(stage_index + 1, number_of_stages, filename),
              "| Valid coordinates: {}/{}".format(valid_coordinates, number_of_points),
              "| Valid strains: {}/{}".format(valid_strains, number_of_points))

print("=" * 60)
if EXPORT_ALL:
    print("FULL DIC EXPORT COMPLETED")
else:
    print("VERIFICATION EXPORT COMPLETED")
print("Total exported stages:", number_of_stages)
print("ROI entries per image:", number_of_points)
print("Total exported point records:", number_of_stages * number_of_points)
print("Output folder:", output_folder)
print("=" * 60)
