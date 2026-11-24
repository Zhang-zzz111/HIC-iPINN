import com.comsol.model.*;
import com.comsol.model.util.*;
import java.util.*;
import java.io.*;

/** Independent steady fields: no GeoStudio field imported or used as an initial guess. */
public class SolveIndependentSteady {
  static final String ROOT="G:/Software/Pycharm/Project1/\u63d0\u4ea4\u7248\u7a0b\u5e8f/comsol\u6a21\u62df";
  static final String OUT=ROOT+"/independent_initial_20261111";
  static String meshSignature(Model m) {
    return Arrays.deepToString(m.component("comp1").mesh("mesh1").getVertex())+
      Arrays.deepToString(m.component("comp1").mesh("mesh1").getElem("quad"));
  }
  static void writeNodes(Model m,String dataset,String path)throws Exception {
    double[][] xy=m.component("comp1").mesh("mesh1").getVertex();
    m.result().numerical().create("exportNodes","Interp");
    m.result().numerical("exportNodes").set("data",dataset);
    m.result().numerical("exportNodes").set("expr",new String[]{"dl.Hp","dl.Hp+y","dl.u/(1[m/s])*86400","dl.v/(1[m/s])*86400"});
    m.result().numerical("exportNodes").setInterpolationCoordinates(xy);
    double[][][] v=m.result().numerical("exportNodes").getData();
    double[][] rows=new double[xy[0].length][6];
    for(int n=0;n<xy[0].length;n++) {
      rows[n][0]=xy[0][n];rows[n][1]=xy[1][n];
      for(int e=0;e<4;e++)rows[n][e+2]=v[e][0][n];
    }
    m.result().table().create("steadyNodes","Table");
    m.result().table("steadyNodes").setColumnHeaders(new String[]{"x_m","z_m","pressure_head_m","total_head_m","qx_m_d","qz_m_d"});
    m.result().table("steadyNodes").setTableData(rows);
    m.result().table("steadyNodes").save(path);
  }
  static void solve(String direction)throws Exception {
    Model m=ModelUtil.load("steady"+direction,ROOT+"/\u6a21\u578b/HIC_COMSOL_"+direction+"_40cases.mph");
    String signature=meshSignature(m);
    for(String tag:m.result().tags())m.result().remove(tag);
    for(String tag:m.result().numerical().tags())m.result().numerical().remove(tag);
    for(String tag:m.result().dataset().tags())m.result().dataset().remove(tag);
    for(String tag:m.batch().tags())m.batch().remove(tag);
    for(String tag:m.sol().tags())m.sol().remove(tag);
    for(String tag:m.study().tags())m.study().remove(tag);
    m.component("comp1").physics("dl").feature("init1").set("InitType","Hp");
    m.component("comp1").physics("dl").feature("init1").set("Hp","left_H0+(right_H-left_H0)*x/(400[m])-y");
    m.component("comp1").func().remove("initInt");
    m.component("comp1").variable("var1").set("water_H","left_H0");
    String old=direction.equals("rise")?"phLeft":"plLeft";
    m.component("comp1").physics("dl").feature().remove(old);
    m.component("comp1").physics("dl").create("phLeftSteady","PressureHead",1);
    m.component("comp1").physics("dl").feature("phLeftSteady").selection().named("selLeft");
    m.component("comp1").physics("dl").feature("phLeftSteady").set("Hp0","left_H0-y");
    m.component("comp1").physics("dl").feature("phLeftSteady").label("Steady initial left head; same physical condition as manuscript Section 2.2");
    m.study().create("stdSteady");
    m.study("stdSteady").create("stat","Stationary");
    m.study("stdSteady").label("Independent COMSOL steady initial field from analytic guess");
    m.study("stdSteady").createAutoSequences("sol");
    String sol=m.sol().tags()[0];
    System.out.println("STEADY_SOLVER "+direction+" "+sol+" "+Arrays.toString(m.sol(sol).feature().tags()));
    m.sol(sol).feature("s1").set("stol","1e-7");
    m.sol(sol).feature("s1").feature("fc1").set("maxiter",100);
    m.sol(sol).feature("s1").feature("fc1").set("dtech","auto");
    m.sol(sol).feature("s1").feature("fc1").set("jtech","onevery");
    m.modelPath(OUT);
    m.label("Independent COMSOL "+direction+" steady initial field, no imported field");
    m.save(OUT+"/COMSOL_"+direction+"_steady_unsolved.mph");
    System.out.println("STEADY_START "+direction+" initial_guess=linear_total_head geostudio_field_function_removed=true");
    long started=System.nanoTime();
    m.sol(sol).runAll();
    if(!signature.equals(meshSignature(m)))throw new RuntimeException("Mesh changed");
    m.result().dataset().create("steadyData","Solution");
    m.result().dataset("steadyData").set("solution",sol);
    writeNodes(m,"steadyData",OUT+"/"+direction+"_steady_nodes.csv");
    m.save(OUT+"/COMSOL_"+direction+"_steady_solved.mph");
    System.out.println("STEADY_OK "+direction+" seconds="+(System.nanoTime()-started)/1e9+" solution="+sol+" mesh_unchanged=true");
    ModelUtil.remove(m.tag());
  }
  public static Model run()throws Exception {
    for(String direction:new String[]{"rise","fall"})solve(direction);
    return ModelUtil.create("SteadyCompleted");
  }
  public static void main(String[] args)throws Exception{run();}
}
