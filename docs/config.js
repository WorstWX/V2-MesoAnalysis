// Viewer settings. The only line you must change is DATA_URL (see SETUP.md, step 6).
window.MESO_CONFIG = {
  // Public address of the S3 bucket, ending in "/". Example:
  // "https://nws-slc-mesoviewer.s3.us-east-1.amazonaws.com/"
  DATA_URL:   DATA_URL: "https://worstwx-mesoanalysis.s3.us-east-2.amazonaws.com/",

  // What opens first (area slug: CONUS, R-Southwest, SLC, GJT, ...; parameter: exact menu name or "")
  DEFAULT_AREA: "CONUS",
  DEFAULT_PARAM: "",

  // Link shown at the bottom of the page (leave "" to hide)
  STREAMLIT_URL: "https://mesoav2test.streamlit.app/",

  // How often to look for a new hour (seconds)
  REFRESH_S: 60,
};
