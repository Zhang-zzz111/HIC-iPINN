import com.comsol.model.*;
import com.comsol.model.util.*;
import java.io.IOException;
import java.util.Locale;

public class ExportComsolCrosscheckSamples {
  private static final String ROOT = "C:/Users/Administrator/Documents/多基线对比PINN/comsol_build_corrected";

  private static void exportDirection(String direction) throws IOException {
    Model model = ModelUtil.load("Crosscheck" + direction,
      ROOT + "/HIC_COMSOL_" + direction + "_40cases_solved_robust_run1.mph");
    double[][] vertices = model.component("comp1").mesh("mesh1").getVertex();
    model.result().numerical().create("interpCross", "Interp");
    model.result().numerical("interpCross").set("data", "dset2");
    model.result().numerical("interpCross").set("expr", new String[]{"dl.Hp+y"});
    model.result().numerical("interpCross").setInterpolationCoordinates(vertices);
    int[] outers = new int[]{1, 20, 40};
    for (int outer : outers) {
      double rate = 0.8 + 0.1 * (outer - 1);
      int day = (int)Math.floor(30.0 / rate + 1e-12);
      model.result().numerical("interpCross").set("outersolnum", outer);
      double[][][] data = model.result().numerical("interpCross").getData();
      int last = data[0].length - 1;
      if (last != day) throw new RuntimeException(direction + " rate=" + rate + " expected final day=" + day + " got=" + last);
      for (int k = 0; k < vertices[0].length; k++) {
        System.out.printf(Locale.US, "CSV,%s,%.1f,%d,%.12g,%.12g,%.12g%n",
          direction, rate, day, vertices[0][k], vertices[1][k], data[0][last][k]);
      }
    }
    ModelUtil.remove(model.tag());
  }

  public static com.comsol.model.Model run() throws IOException {
    System.out.println("CSV,direction,rate,day,x_m,y_m,total_head_m");
    exportDirection("rise");
    exportDirection("fall");
    return ModelUtil.create("CrosscheckComplete");
  }

  public static void main(String[] args) throws IOException { run(); }
}
